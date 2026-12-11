"""Shorter, operator-triggered waste-picking trial loop for the Niryo Ned2.

Set the saved observation pose in Niryo Studio. O verifies it. SPACE captures and previews both points.
Use 1–3 for multiple targets. B or M requests a pickup. R toggles pickup Z reuse.
C changes calibration mode. Q quits. Start with the conveyor belt stopped.
"""
import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile
import time
import uuid

import numpy as np
from PIL import Image, ImageDraw

EXPECTED = {0: 'plastic', 1: 'cardboard', 2: 'metal'}
# KETCHUP_FIXED: taught clockwise from the bottom-right marker in the observation image.
WORKSPACE_XY_M = (
    (0.0845538, 0.1330395), (-0.0798711, 0.1413769),
    (-0.0755780, 0.3140028), (0.0937028, 0.3062816),
)
PILOT_MARGIN_MM = 7.1  # One observed pointer miss on the mat, used as a provisional allowance.
WORKSPACE_MAX_Z_MM = 5.623  # Highest taught marker in KETCHUP_FIXED.
POINT_KEYS = {'b': 'bbox_centre_xy', 'm': 'mask_point_xy'}
OBJECT_KEYS = ('1', '2', '3')
TOOL_PREFIXES = {'suction': 'VACUUM_PUMP', 'gripper': 'GRIPPER_'}
OBSERVATION_POSE_NAME = 'ketchup_observe'
BIN_DROP_POSE_NAME = 'bin_drop'
ARM_SPEED_PERCENT = 10  # Set to None to let Niryo Studio control the speed.
DEFAULT_TRANSFER_Z_MM = {'fixed': 285.0, 'conveyor': 365.0}  # Robot-base millimetres.
POSE_POSITION_TOLERANCE_MM = 2.0
FIXED_PICKUP_X_OFFSET_MM = -4.0
FIXED_SUCTION_X_OFFSET_MM = -11.0
FIXED_SUCTION_Y_OFFSET_MM = -4.0
CONVEYOR_MANUAL_X_TEST_OFFSET_MM = 12.0
FIXED_MARKER_ORDER = ('bottom-right', 'bottom-left', 'top-left', 'top-right')
CONVEYOR_MARKER_ORDER = ('top-left', 'top-right', 'bottom-right', 'bottom-left')


def bounding_box_centre(box, width, height):
    """Return the centre of a positive-area box clipped to the image."""
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        return None
    left, top, right, bottom = box
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right <= left or bottom <= top:
        return None
    return [(left + right) / 2, (top + bottom) / 2]


def rasterise_polygon(polygon, width, height):
    """Fill the saved prediction polygon on the original image grid."""
    canvas = Image.new('1', (width, height))
    if polygon is not None:
        vertices = np.asarray(polygon, dtype=float)
        if vertices.ndim == 2 and vertices.shape[1] == 2 and np.isfinite(vertices).all():
            points = [(round(x), round(y)) for x, y in vertices]
            if len(set(points)) >= 3:
                ImageDraw.Draw(canvas).polygon(points, fill=1)
    return np.asarray(canvas, dtype=bool)


def squared_distance_to_background(mask):
    """Compute exact squared Euclidean distances on a background-padded mask."""
    try:
        import cv2
    except ImportError:
        pass  # The standalone offline comparison also works without OpenCV.
    else:
        distances = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return np.rint(distances.astype(np.float64) ** 2).astype(np.int64)
    height, width = mask.shape
    columns = np.arange(width)
    # For every pixel, find the closest background column in the same row.
    left = np.maximum.accumulate(np.where(mask, -width, columns), axis=1)
    right = np.minimum.accumulate(np.where(mask, 2 * width, columns)[:, ::-1], axis=1)[:, ::-1]
    horizontal = np.minimum(columns - left, right - columns) ** 2

    # Compare that horizontal distance plus the vertical offset across rows.
    distances = np.zeros_like(horizontal)
    rows = np.arange(height)
    for column in np.flatnonzero(mask.any(axis=0)):
        foreground_rows = np.flatnonzero(mask[:, column])
        vertical = (foreground_rows[:, None] - rows) ** 2
        distances[foreground_rows, column] = (vertical + horizontal[:, column]).min(axis=1)
    return distances


def mask_picking_point(mask):
    """Return the most interior pixel and its distance to background in pixels."""
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return None, None
    y0, x0 = int(rows.min()), int(columns.min())
    crop = mask[y0:rows.max() + 1, x0:columns.max() + 1]
    # Treat pixels beyond the image or the crop as background.
    distances = squared_distance_to_background(np.pad(crop, 1))[1:-1, 1:-1]
    best_distance = distances.max()
    candidates = np.argwhere(distances == best_distance)
    centre = np.array([rows.mean() - y0, columns.mean() - x0])
    # Among equal maxima, prefer the closest to the centroid, then top-left order.
    yy, xx = candidates[((candidates - centre) ** 2).sum(axis=1).argmin()]
    return [int(xx) + x0, int(yy) + y0], math.sqrt(int(best_distance))


def select_points(box, mask):
    """Return the two candidate points and the mask point's clearance in pixels."""
    height, width = mask.shape
    box_point = bounding_box_centre(box, width, height)
    mask_point, clearance = mask_picking_point(mask)
    return box_point, mask_point, clearance


def draw_marker(draw, point, label, colour):
    if point is None:
        return
    x, y = (round(value) for value in point)
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colour, outline='black', width=2)
    draw.text((max(0, x + 9), max(0, y - 9)), label, fill='white', stroke_width=2, stroke_fill='black')


def save_point_comparison(frame, predictions, scene, output, settings, detection=None):
    width, height = frame.size
    box_panel, mask_panel = frame.copy(), frame.copy()
    box_draw, mask_draw = ImageDraw.Draw(box_panel), ImageDraw.Draw(mask_panel)
    mask_fill = Image.new('RGB', frame.size, '#34d4ff')
    rows = []
    for index, prediction in enumerate(predictions, 1):
        if detection is not None and index != detection:
            continue
        box = prediction['box_xyxy_pixels']
        polygon = prediction.get('mask_polygon_pixels')
        mask = rasterise_polygon(polygon, width, height)
        box_point, mask_point, clearance = select_points(box, mask)
        centroid = None
        if mask_point is not None:
            mask_rows, mask_columns = np.nonzero(mask)
            centroid = [float(mask_columns.mean()), float(mask_rows.mean())]
        if box_point is not None:
            box_draw.rectangle(tuple(box), outline='#34d4ff', width=2)
        if mask_point is not None:
            mask_panel.paste(mask_fill, mask=Image.fromarray(mask.astype(np.uint8) * 96))
        rows.append({'detection': index, 'class_name': prediction['class_name'],
                     'confidence': prediction['confidence'], 'bbox_centre_xy': box_point,
                     'mask_centroid_xy': centroid,
                     'mask_point_xy': mask_point, 'mask_clearance_pixels': clearance,
                     'mask_status': 'selected' if mask_point is not None else 'no_usable_mask'})
    for row in rows:
        label = f"{row['detection']} {row['class_name']}"
        draw_marker(box_draw, row['bbox_centre_xy'], label, '#ffce35')
        draw_marker(mask_draw, row['mask_point_xy'], label, '#ffce35')

    preview = Image.new('RGB', (width * 2, height + 30), '#182331')
    preview.paste(box_panel, (0, 30))
    preview.paste(mask_panel, (width, 30))
    heading = ImageDraw.Draw(preview)
    heading.text((10, 9), 'Bounding-box centre', fill='white')
    heading.text((width + 10, 9), 'Mask point: maximum distance to background', fill='white')
    output.mkdir(parents=True, exist_ok=False)
    preview.save(output / 'comparison.png')
    with (output / 'points.json').open('w', encoding='utf-8') as file:
        json.dump({'source_scene': str(scene.resolve()), 'image_size': [width, height],
                   'selected_detection': detection, 'prediction_settings': settings, 'detections': rows}, file, indent=2)
    print(f'{scene.name}: {len(rows)} detections, {sum(row["mask_point_xy"] is not None for row in rows)} mask points')
    return preview, rows


def write_image(path, frame):
    import cv2

    ok, encoded = cv2.imencode('.png', frame)
    if not ok:
        raise IOError('Could not encode image: ' + str(path))
    encoded.tofile(str(path))


def rows_from_result(result):
    if result.boxes is None:
        return []
    boxes = result.boxes.xyxy.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    polygons = result.masks.xy if result.masks is not None else None
    rows = []
    for i, (box, cls, score) in enumerate(zip(boxes, classes, scores)):
        cls = int(cls)
        row = {'class_id': cls, 'class_name': EXPECTED[cls],
               'confidence': float(score), 'box_xyxy_pixels': box}
        if polygons is not None:
            row['mask_polygon_pixels'] = polygons[i].tolist()
        rows.append(row)
    return rows


def compare(frame, model, folder, number, args):
    import cv2

    scene = folder / f'scene_{number:04d}'
    scene.mkdir()
    write_image(scene / 'original.png', frame)
    captured_at = datetime.now(timezone.utc).isoformat()
    print(f'Running segmentation on scene {number}...', flush=True)
    start = time.perf_counter()
    result = model.predict(frame, imgsz=640, conf=args.conf, iou=.7,
                           device='cpu', rect=False, verbose=False)[0]
    elapsed = time.perf_counter() - start
    detections = rows_from_result(result)
    settings = {'imgsz': 640, 'conf': args.conf, 'iou': .7, 'device': 'cpu', 'rect': False}
    record = {'captured_utc': captured_at, 'image_width': frame.shape[1], 'image_height': frame.shape[0],
              'settings': settings, 'purpose': 'Qualitative segmentation preview; not a scored benchmark',
              'models': {'segment': {'predictions': detections, 'call_seconds_including_pre_post': elapsed,
                                     'ultralytics_speed': result.speed}}}
    (scene / 'predictions.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    write_image(scene / 'segment.png', result.plot(boxes=False, masks=True))
    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    preview, points = save_point_comparison(rgb, detections, scene, scene / 'picking_points', settings)
    display = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR)
    copyfile(scene / 'picking_points' / 'comparison.png', scene / 'comparison.png')
    print(f'Segment: {len(detections)} objects ({elapsed:.2f}s CPU call). Saved: {scene.resolve()}', flush=True)
    return display, detections, points


def workspace_corners(frame):
    import cv2
    from pyniryo.vision.markers_detection import find_markers_from_img_thresh

    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    threshold = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 15, 25)
    candidates = [marker.get_center() for marker in find_markers_from_img_thresh(threshold)]
    # Require one marker in each corner of the established fixed-workspace view.
    zones = ((.60, .86, .67, .95), (.14, .38, .67, .95),
             (.14, .38, .10, .36), (.60, .86, .10, .36))
    corners = []
    for x_min, x_max, y_min, y_max in zones:
        matches = [(x, y) for x, y in candidates
                   if x_min < x / width < x_max and y_min < y / height < y_max]
        if len(matches) != 1:
            raise ValueError('Could not identify four unambiguous workspace markers. Check the observation view.')
        corners.append(matches[0])
    return np.asarray(corners, dtype=np.float32)


def click_workspace_corners(frame, labels=FIXED_MARKER_ORDER):
    import cv2

    window = 'Workspace markers | Enter confirm | C clear | Q cancel'
    corners = []

    def add_corner(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < len(labels):
            corners.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(window, frame)
    cv2.setMouseCallback(window, add_corner)
    try:
        while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
            preview = frame.copy()
            for index, (x, y) in enumerate(corners, 1):
                cv2.circle(preview, (x, y), 6, (0, 220, 255), 2)
                cv2.putText(preview, str(index), (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 220, 255), 2)
            message = (f'Click {len(corners) + 1}: {labels[len(corners)]}' if len(corners) < 4 else
                       'Check the marker centres, then press Enter')
            cv2.rectangle(preview, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(preview, message, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .56, (255, 255, 255), 1)
            cv2.imshow(window, preview)
            key = chr(cv2.waitKey(100) & 255).lower()
            if key in ('q', '\x1b'):
                break
            if key == 'c':
                corners.clear()
            if key in ('\r', '\n') and len(corners) == 4:
                points = np.asarray(corners, dtype=np.float32)
                by_position = dict(zip(labels, points))
                br, bl, tl, tr = (by_position[position] for position in FIXED_MARKER_ORDER)
                if (br[0] > bl[0] and tr[0] > tl[0] and br[1] > tr[1] and bl[1] > tl[1]
                        and cv2.isContourConvex(points)
                        and cv2.contourArea(points, oriented=True) > .05 * np.prod(frame.shape[:2])):
                    return points
                print('Marker order or spacing is incorrect. Please click the four centres again.', flush=True)
                corners.clear()
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass  # The user already closed the marker window.
    raise ValueError('Marker selection cancelled. Press SPACE to try again.')


def robot_targets(corners, workspace, matrix, row, polygon, margin):
    import cv2

    def project(points):
        pixels = np.asarray(points, dtype=np.float32).reshape(1, -1, 2)
        return cv2.perspectiveTransform(pixels, matrix)[0]

    mask_outline = project(polygon) if polygon is not None and len(polygon) >= 3 else None
    targets = {}
    rejected = {}
    for key in POINT_KEYS.values():
        point = row[key]
        if point is None:
            rejected[key] = 'The prediction produced no point for this method.'
            continue
        if cv2.pointPolygonTest(corners, tuple(point), False) < 0:
            rejected[key] = 'The point falls outside the workspace markers in the image.'
            continue
        xy_mm = tuple(float(value) for value in project([point])[0])
        if not np.isfinite(xy_mm).all() or cv2.pointPolygonTest(workspace, xy_mm, True) < PILOT_MARGIN_MM:
            rejected[key] = 'The point could not be mapped within the usable robot workspace.'
            continue
        clearance = None if mask_outline is None else cv2.pointPolygonTest(mask_outline, xy_mm, True)
        targets[key] = {'image_xy': point, 'nominal_robot_xy_mm': list(xy_mm), 'robot_xy_mm': list(xy_mm),
                        'visible_mask_clearance_mm': clearance,
                        'meets_planar_clearance_allowance': None if clearance is None else clearance >= margin}
    return targets, rejected


def contact_height_mm(value):
    value = value.strip().lower()
    for unit, scale in (('mm', 1), ('cm', 10), ('m', 1000)):
        if value.endswith(unit):
            return float(value[:-len(unit)]) * scale
    return float(value)


def read_contact_height(hover_z_mm, floor_z_mm):
    while True:
        entered = input('Enter measured contact Z (e.g. 49 mm, 4.9 cm or 0.049 m), or Enter to cancel: ').strip()
        if not entered:
            return None
        try:
            z_mm = contact_height_mm(entered)
        except ValueError:
            print('Enter a number with mm, cm or m. A bare number is in mm. Try again.', flush=True)
            continue
        if floor_z_mm < z_mm < hover_z_mm:
            return z_mm
        bounds = (f'between {floor_z_mm:g} mm (workspace) and {hover_z_mm:.1f} mm (hover)'
                  if math.isfinite(hover_z_mm) else f'above {floor_z_mm:g} mm (workspace)')
        print(f'Entered Z is {z_mm:g} mm. Use a value {bounds}. Try again.', flush=True)


def orientation_quaternion(rpy):
    cr, cp, cy = np.cos(np.asarray(rpy) / 2)
    sr, sp, sy = np.sin(np.asarray(rpy) / 2)
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy])


def verify_pose_and_tool(robot, expected_pose, tcp, tool_id, stage='Before motion', settle=False, read_pose=None,
                         check_orientation=True, allow_pose_mismatch=False):
    current_tool = robot.get_current_tool_id().name
    if current_tool != tool_id:
        raise RuntimeError(f'{stage}: the Ned2 reports {current_tool}, expected {tool_id}.')
    current_tcp = np.asarray(robot.get_tcp(), dtype=float)
    if current_tcp.shape != (6,) or not np.allclose(current_tcp, tcp, atol=1e-5, rtol=0):
        raise RuntimeError(f'{stage}: tool centre point changed from {list(tcp)} to {current_tcp.tolist()} (m, rad).')

    read_pose = robot.get_pose if read_pose is None else read_pose
    expected_rotation = orientation_quaternion(expected_pose[3:]) if check_orientation else None
    for attempt in range(11 if settle else 1):
        if attempt:
            time.sleep(.1)
        now = np.asarray(read_pose().to_list(), dtype=float)
        if now.shape != (6,) or not np.isfinite(now).all():
            raise RuntimeError(f'{stage}: the Ned2 returned an invalid pose.')
        delta_mm = 1000 * (now[:3] - expected_pose[:3])
        angle = None
        if expected_rotation is not None:
            dot = abs(np.dot(orientation_quaternion(now[3:]), expected_rotation))
            angle = 2 * math.acos(min(1.0, dot))
        if np.max(np.abs(delta_mm)) <= POSE_POSITION_TOLERANCE_MM and (angle is None or angle <= .02):
            return now
    if allow_pose_mismatch:
        return None
    dx, dy, dz = delta_mm
    rotation_error = '' if angle is None else f' and {math.degrees(angle):.1f}° in orientation'
    raise RuntimeError(f'{stage}: pose differs by X={dx:+.1f}, Y={dy:+.1f}, Z={dz:+.1f} mm{rotation_error}.')


def check_collision_stop(robot, stage):
    try:
        detected = getattr(robot, 'collision_detected', False)
    except Exception as error:
        if 'unknown command' in str(error).lower():
            return  # Older controllers handle collision stops in their motion commands.
        raise RuntimeError(f'{stage}: could not read collision status: {error}') from error
    status = str(detected).strip().lower()
    if status in ('false', '0'):
        return
    if status in ('true', '1'):
        raise RuntimeError(f'{stage}: collision stop is active (robot reported {detected!r}). Check Niryo Studio before retrying.')
    raise RuntimeError(f'{stage}: unrecognized collision status {detected!r}. Check Niryo Studio before retrying.')


def move_to_observation(robot, observation, stage, verify_only=False):
    check_collision_stop(robot, stage)
    # Keep the saved pose's frame, units and orientation convention intact.
    saved = observation['saved']
    xyz, _ = pose_xyz_m(saved, observation['name'])
    read_pose = robot.get_pose
    legacy_readback = False
    reference_orientation = saved.to_list()[3:]
    orientation_source = 'saved_pose'
    if saved.metadata.version == 2:
        read_v2 = getattr(robot, 'get_pose_v2', None)
        if 'legacy_readback' not in observation:
            observation['legacy_readback'] = read_v2 is None
            if read_v2 is not None:
                try:
                    read_v2()
                except Exception as error:
                    if 'unknown command' not in str(error).lower():
                        raise RuntimeError(f'{stage}: reading the V2 robot pose failed: {error}') from error
                    observation['legacy_readback'] = True
            if observation['legacy_readback'] and not verify_only:
                print('The controller uses legacy pose readback. '
                      'The first verified observation becomes the orientation reference for returns.', flush=True)
        legacy_readback = observation['legacy_readback']
        if legacy_readback:
            reference_orientation = observation['pose'][3:] if 'pose' in observation else None
            orientation_source = 'initial_observation' if reference_orientation is not None else 'recorded_on_arrival'
        else:
            read_pose = read_v2
    expected = np.r_[xyz, reference_orientation if reference_orientation is not None else [0, 0, 0]]
    actual = None
    if verify_only and reference_orientation is None:
        actual = verify_pose_and_tool(robot, expected, observation['tcp'], observation['tool_id'],
                                      stage=stage, read_pose=read_pose, check_orientation=False)
        confirmed = input(f'In Niryo Studio, confirm you reached the saved pose {observation["name"]} '
                          'and the camera view matches. Type YES to continue: ').strip().upper()
        if confirmed != 'YES':
            raise RuntimeError('Observation pose confirmation cancelled.')
        actual = verify_pose_and_tool(robot, actual, observation['tcp'], observation['tool_id'],
                                      stage=stage, read_pose=read_pose)
        reference_orientation = actual[3:].tolist()
        orientation_source = 'studio_confirmation'
    elif reference_orientation is not None:
        actual = verify_pose_and_tool(robot, expected, observation['tcp'], observation['tool_id'],
                                      stage=stage, read_pose=read_pose, allow_pose_mismatch=not verify_only)
    motion_sent = actual is None
    if motion_sent:
        try:
            robot.move(saved, linear=True)
        except Exception as error:
            raise RuntimeError(f'{stage}: moving to {observation["name"]} failed: {error}') from error
        actual = verify_pose_and_tool(robot, expected, observation['tcp'], observation['tool_id'],
                                      stage=stage, settle=True, read_pose=read_pose,
                                      check_orientation=reference_orientation is not None)
    else:
        print(f'{stage}: already at {observation["name"]}.', flush=True)
    error_mm = ((actual[:3] - expected[:3]) * 1000).tolist()
    orientation_message = ('orientation recorded for future returns' if reference_orientation is None else
                           f'orientation verified against {orientation_source.replace("_", " ")}')
    print(f'{stage}: verified X/Y/Z ({actual[0]*1000:.1f}, {actual[1]*1000:.1f}, {actual[2]*1000:.1f} mm) '
          f'against {observation["name"]}, {orientation_message}.', flush=True)
    return {'target_xyz_m': xyz.tolist(), 'reference_orientation_rad': reference_orientation,
            'actual_pose_m_rad': actual.tolist(), 'xyz_error_mm': error_mm,
            'motion_sent': motion_sent,
            'orientation_source': orientation_source, 'pose_version': 1 if legacy_readback else saved.metadata.version}


def pose_xyz_m(pose, name):
    values = np.asarray(pose.to_list(), dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f'{name} has invalid coordinates.')
    if pose.metadata.frame not in ('', 'world', 'base_link'):
        raise ValueError(f'Save {name} in the robot base frame.')
    units = {'METERS': 1, 'MILLIMETERS': 1000}
    units_per_m = units[pose.metadata.length_unit.name]
    return values[:3] / units_per_m, units_per_m


def apply_arm_speed(robot):
    if ARM_SPEED_PERCENT is None:
        print('Arm speed is controlled by Niryo Studio.', flush=True)
        return
    robot.set_arm_max_velocity(ARM_SPEED_PERCENT)
    print(f'Arm speed limit sent to Ned2: {ARM_SPEED_PERCENT}%', flush=True)


def run_pickup(robot, z_mm, observation, plan, scene, method, detection, args, torque_settings):
    check_collision_stop(robot, 'Before pickup')
    target = plan['objects'][detection]['targets'][method]
    correction = [0.0, 0.0]
    fixed_pickup_x = FIXED_PICKUP_X_OFFSET_MM if args.workspace == 'fixed' else 0.0
    fixed_pickup_y = 0.0
    if args.workspace == 'fixed' and plan['tool_mode'] == 'suction':
        fixed_pickup_x = FIXED_SUCTION_X_OFFSET_MM
        fixed_pickup_y = FIXED_SUCTION_Y_OFFSET_MM
    manual_x_test = CONVEYOR_MANUAL_X_TEST_OFFSET_MM if args.workspace == 'conveyor' and plan['calibration_mode'] == 2 else 0.0
    profile = plan.get('xy_correction_profile')
    correction_status = 'disabled'
    if plan['calibration_mode'] == 3:
        if profile is None:
            raise ValueError('Set up the X/Y correction and tested height range for calibration mode 3.')
        if profile['tool_mode'] != plan['tool_mode']:
            raise ValueError(f'The correction is for {profile["tool_mode"]}. Load the summary for the attached tool.')
        low, high = profile['z_range_mm']
        correction_status = 'outside_height_range'
        if low <= z_mm <= high:
            correction = list(profile['xy_mm'])
            correction_status = 'applied'
    correction[0] += fixed_pickup_x + manual_x_test
    correction[1] += fixed_pickup_y
    if any(correction):
        import cv2

        corrected_xy = tuple(value + offset for value, offset in zip(target['nominal_robot_xy_mm'], correction))
        workspace = np.asarray(plan['workspace_xy_mm'], dtype=np.float32)
        if not np.isfinite(corrected_xy).all() or cv2.pointPolygonTest(workspace, corrected_xy, True) < PILOT_MARGIN_MM:
            raise ValueError('The corrected picking point is outside the usable robot workspace.')
        target = {**target, 'robot_xy_mm': list(corrected_xy)}
    tcp, tool_id = plan['tcp'], plan['tool_id']
    current = verify_pose_and_tool(robot, plan['start_pose_m_rad'], tcp, tool_id, stage='Before pickup')
    drop = robot.get_pose_saved(args.bin_drop_pose)
    drop_xyz, drop_units = pose_xyz_m(drop, args.bin_drop_pose)
    camera = observation['saved']
    camera_xyz, camera_units = pose_xyz_m(camera, observation['name'])
    hover_z = current[2]
    if not args.workspace_floor_mm < z_mm < hover_z * 1000:
        raise ValueError(f'Contact Z must be between {args.workspace_floor_mm:g} and {hover_z * 1000:.1f} mm. Press Z to change it.')
    transfer_z = args.transfer_z_mm / 1000
    if transfer_z < max(hover_z, drop_xyz[2], camera_xyz[2]):
        raise ValueError(f'Fixed transfer Z={args.transfer_z_mm:g} mm must be at or above the camera, hover and bin heights.')
    bin_above = drop.copy_with_offsets(z_offset=(transfer_z - drop_xyz[2]) * drop_units)
    camera_above = camera.copy_with_offsets(z_offset=(transfer_z - camera_xyz[2]) * camera_units)

    record = {'workspace': args.workspace, 'pickup_z_mm': z_mm,
              'method': method, 'detection': int(detection), 'class_name': plan['objects'][detection]['class_name'],
              'observation_pose_name': observation['name'], 'observation_pose_m_rad': observation['pose'],
              'drop_pose_name': args.bin_drop_pose, 'tool_mode': plan['tool_mode'], 'tool_id': tool_id,
              'calibration_mode': plan['calibration_mode'], 'xy_correction_mm': correction,
              'fixed_pickup_x_offset_mm': fixed_pickup_x,
              'fixed_pickup_y_offset_mm': fixed_pickup_y,
              'manual_x_test_offset_mm': manual_x_test,
              'xy_correction_status': correction_status, 'xy_correction_profile': profile,
              'nominal_robot_xy_mm': target['nominal_robot_xy_mm'], 'robot_xy_mm': target['robot_xy_mm'],
              'requested_arm_speed_percent': ARM_SPEED_PERCENT,
              'transfer_z_mm': transfer_z * 1000,
              'finger_close_torque_percent': torque_settings.get('max_torque_percentage'),
              'finger_hold_torque_percent': torque_settings.get('hold_torque_percentage'),
              'command_status': 'started', 'pickup_success': None}
    log_path = scene / 'picking_points' / 'pickup.json'
    log_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    apply_arm_speed(robot)
    hover = [value / 1000 for value in target['robot_xy_mm']] + current[2:].tolist()
    contact = hover[:2] + [z_mm / 1000] + hover[3:]
    lift = hover[:2] + [transfer_z] + hover[3:]
    record.update(hover_pose_m_rad=hover, contact_pose_m_rad=contact)
    log_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    if plan['tool_mode'] == 'gripper':
        robot.release_with_tool()
    print(f'Picking object {detection}, then taking it directly to {args.bin_drop_pose} '
          f'at Z={transfer_z * 1000:.1f} mm.', flush=True)
    robot.move_linear_pose(*hover)
    robot.move_linear_pose(*contact)
    if torque_settings:
        robot.close_gripper(**torque_settings)
    else:
        robot.grasp_with_tool()
    time.sleep(1)
    robot.move_linear_pose(*lift)
    record['command_status'] = 'lift_command_completed'
    log_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    robot.move(bin_above, linear=True)
    if bin_above.z != drop.z:
        robot.move(drop, linear=True)
    robot.release_with_tool()
    record['command_status'] = 'bin_release_command_completed'
    log_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    try:
        if bin_above.z != drop.z:
            robot.move(bin_above, linear=True)
        if transfer_z - camera_xyz[2] > .002:
            robot.move(camera_above, linear=True)
        record['observation_return'] = move_to_observation(robot, observation, stage='Return after bin drop')
    except Exception as error:
        record.update(command_status='observation_return_failed', observation_return_error=str(error))
        log_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
        raise
    record['command_status'] = 'returned_to_observation'
    log_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(f'Back at {observation["name"]}. Capturing the remaining objects.', flush=True)



CONVEYOR_WORKSPACE_NAME = 'ayodele_final_conveyer'
CONVEYOR_OBSERVATION_POSE_NAME = 'conveyer_observation_pose_Ayodele'
FIXED_XY_CORRECTIONS_MM = {'gripper': (-16.06, 0.74), 'suction': (-14.72, -6.22)}
CALIBRATION_MODES = {'1': 'Automatic markers', '2': 'Manual markers', '3': 'Manual markers + X/Y correction'}


def pickup_z_range(z_range_mm):
    if len(z_range_mm) != 2:
        raise ValueError('Enter two Z values in mm. Repeat the value for a single tested Z.')
    low, high = map(float, z_range_mm)
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError('Enter the tested pickup Z range in mm as minimum then maximum.')
    return [low, high]


def load_xy_correction(args, path, z_range_mm):
    z_range_mm = pickup_z_range(z_range_mm)
    record = json.loads(path.read_text(encoding='utf-8-sig'))
    if (not isinstance(record, dict) or record.get('workspace') != args.workspace
            or record.get('observation_pose') != args.observation_pose):
        raise ValueError('Choose a checkerboard summary for this workspace and observation pose.')
    workspace_hash = getattr(args, 'workspace_points_sha256', None)
    if args.workspace == 'conveyor' and (
            not workspace_hash or record.get('workspace_name') != CONVEYOR_WORKSPACE_NAME
            or record.get('workspace_points_sha256') != workspace_hash):
        raise ValueError(f'Choose a checkerboard summary measured with the current {CONVEYOR_WORKSPACE_NAME} export.')
    if record.get('baseline_marker_mode') != 2:
        raise ValueError('Use a checkerboard summary recorded with manual markers (--marker-mode 2).')
    offset = record.get('correction_to_add_xy_mm')
    if not isinstance(offset, list) or len(offset) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in offset):
        raise ValueError('The checkerboard summary needs finite X and Y corrections.')
    tool_mode = record.get('tool')
    if tool_mode not in TOOL_PREFIXES:
        raise ValueError('Choose a checkerboard summary measured with the suction or two-finger gripper.')
    return {'source': str(path.resolve()), 'tool_mode': tool_mode, 'xy_mm': offset, 'z_range_mm': z_range_mm}


def setup_xy_correction(args, tool_mode, z_range_mm):
    tool = 'Two-finger gripper' if tool_mode == 'gripper' else 'Suction gripper'
    if args.workspace == 'conveyor':
        path = input(f'{tool} {CONVEYOR_WORKSPACE_NAME} summary.json path (Enter to cancel): ').strip().strip('"')
        if not path:
            return None
    else:
        offset = FIXED_XY_CORRECTIONS_MM[tool_mode]
        print(f'Fixed workspace, {tool.lower()}  X {offset[0]:+.2f} mm, Y {offset[1]:+.2f} mm.')
    if z_range_mm is None:
        z_range_mm = input('Tested pickup Z range in mm (minimum maximum, Enter to cancel): ').split()
        if not z_range_mm:
            return None
    if args.workspace == 'conveyor':
        profile = load_xy_correction(args, Path(path).expanduser(), z_range_mm)
        if profile['tool_mode'] != tool_mode:
            raise ValueError(f'Choose the checkerboard summary for the attached {tool.lower()}.')
        return profile
    return {'source': 'Fixed-workspace checkerboard repeat, 2026-12-01',
            'tool_mode': tool_mode, 'xy_mm': list(offset), 'z_range_mm': pickup_z_range(z_range_mm)}


def conveyor_workspace_file():
    folder = Path(__file__).resolve().parent
    default = folder / f'{CONVEYOR_WORKSPACE_NAME}.json'
    if default.is_file():
        return default
    # Reuse an export already used for this conveyor's checkerboard measurements.
    exports = set()
    for path in (folder / 'calibration_runs').glob('conveyor_*/summary.json'):
        try:
            record = json.loads(path.read_text(encoding='utf-8-sig'))
            if (not isinstance(record, dict) or record.get('workspace') != 'conveyor'
                    or record.get('workspace_name') != CONVEYOR_WORKSPACE_NAME
                    or record.get('observation_pose') != CONVEYOR_OBSERVATION_POSE_NAME
                    or not isinstance(record.get('workspace_json'), str) or not record['workspace_json']):
                continue
            export = folder / Path(record['workspace_json']).expanduser()
            if export.is_file():
                exports.add(export.resolve())
        except (OSError, ValueError):
            continue
    return next(iter(exports)) if len(exports) == 1 else None


def workspace_config(args):
    if args.workspace is None:
        while True:
            choice = input('Workspace: 1 Fixed | 2 Conveyor: ').strip()
            if choice in ('1', '2'):
                args.workspace = 'fixed' if choice == '1' else 'conveyor'
                break
    args.bin_drop_pose = BIN_DROP_POSE_NAME
    if args.workspace == 'fixed':
        args.observation_pose = OBSERVATION_POSE_NAME
    else:
        args.observation_pose = CONVEYOR_OBSERVATION_POSE_NAME
        if args.workspace_json is None:
            args.workspace_json = conveyor_workspace_file()
    if args.workspace_json is None:
        if args.workspace == 'fixed':
            return np.asarray(WORKSPACE_XY_M, dtype=np.float32) * 1000, WORKSPACE_MAX_Z_MM, None
        return None, None, None
    record = json.loads(args.workspace_json.read_text(encoding='utf-8-sig'))
    if not isinstance(record, dict):
        raise ValueError('Choose the exported workspace JSON containing the four robot markers.')
    if args.workspace == 'conveyor' and record.get('workspace_name') != CONVEYOR_WORKSPACE_NAME:
        raise ValueError(f'Export and select the Niryo workspace named {CONVEYOR_WORKSPACE_NAME}.')
    recorded_ip = record.get('robot_ip')
    expected_ip = getattr(args, 'ip', None)
    if recorded_ip and expected_ip and recorded_ip != expected_ip:
        raise ValueError(f'The workspace JSON belongs to robot {recorded_ip}, expected {expected_ip}.')
    try:
        corners = np.asarray([[point[axis] for axis in 'xyz'] for point in record['points']], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Choose the exported workspace JSON containing the four robot markers.') from error
    if corners.shape != (4, 3) or not np.isfinite(corners).all():
        raise ValueError('The workspace JSON must contain four finite robot-base XYZ marker positions in meters.')
    if args.workspace == 'conveyor':
        stored_order = record.get('marker_order')
        if record.get('coordinate_unit') != 'm' or stored_order not in (list(CONVEYOR_MARKER_ORDER), list(FIXED_MARKER_ORDER)):
            raise ValueError('Re-export the conveyor workspace with its marker positions in meters.')
        indices = [stored_order.index(position) for position in CONVEYOR_MARKER_ORDER]
        if [record['points'][index].get('point_id') for index in indices] != [1, 2, 3, 4]:
            raise ValueError('Re-export the conveyor with Niryo IDs 1–4 starting at the top-left and proceeding clockwise.')
        corners = corners[indices]
        args.workspace_name = CONVEYOR_WORKSPACE_NAME
        args.workspace_points_sha256 = hashlib.sha256(json.dumps(record['points'], sort_keys=True).encode('utf-8')).hexdigest()
    pixels = record.get('image_points')
    if pixels is not None:
        pixels = np.asarray(pixels, dtype=np.float32)
        if pixels.shape != (4, 2) or not np.isfinite(pixels).all():
            raise ValueError('image_points must contain the four corresponding marker centers in pixels.')
        if args.workspace == 'conveyor':
            pixels = pixels[indices]
    return corners[:, :2].copy() * 1000, float(corners[:, 2].max()) * 1000, pixels


def read_marker_corners(frame, args, mode, reference):
    import cv2

    if mode != '1':
        order = CONVEYOR_MARKER_ORDER if args.workspace == 'conveyor' else FIXED_MARKER_ORDER
        return click_workspace_corners(frame, order)
    if args.workspace == 'fixed' and reference is None:
        return workspace_corners(frame)
    if reference is None:
        raise ValueError('Automatic mode needs the four conveyor image_points. Press C for manual mode.')
    from pyniryo.vision.markers_detection import find_markers_from_img_thresh

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    threshold = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 15, 25)
    found = np.asarray([marker.get_center() for marker in find_markers_from_img_thresh(threshold)])
    if not len(found):
        raise ValueError('No markers found. Check the observation view or use manual mode.')
    distances = np.linalg.norm(reference[:, None] - found[None, :], axis=2)
    indices = distances.argmin(axis=1)
    if len(set(indices)) != 4 or np.any(distances[np.arange(4), indices] > .04 * min(frame.shape[:2])):
        raise ValueError('Could not match all four markers to the reference. Recapture or use manual mode.')
    return np.asarray(found[indices], dtype=np.float32)


def workspace_transform(corners, workspace):
    import cv2

    if any(not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) <= 0 for polygon in (corners, workspace)):
        raise ValueError('The four camera and robot reference points must follow the perimeter in matching order.')
    matrix = cv2.getPerspectiveTransform(corners, workspace)
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError('The workspace markers did not produce a valid mapping.')
    return matrix


def map_points(frame, scene, args, observation, points, detections, corners, workspace, mode):
    matrix = workspace_transform(corners, workspace)
    objects = {}
    allowance = PILOT_MARGIN_MM
    if observation['mode'] == 'suction' and args.cup_diameter_mm:
        allowance += args.cup_diameter_mm / 2
    for row in points[:len(OBJECT_KEYS)]:
        number = row['detection']
        outline = detections[number - 1].get('mask_polygon_pixels')
        targets, rejected = robot_targets(corners, workspace, matrix, row, outline, allowance)
        objects[str(number)] = {'class_name': row['class_name'], 'targets': targets, 'rejected': rejected}
    plan = {'workspace': args.workspace, 'objects': objects, 'start_pose_m_rad': observation['pose'],
            'calibration_mode': int(mode), 'tool_mode': observation['mode'], 'tcp': observation['tcp'],
            'tool_id': observation['tool_id'], 'marker_pixels': corners.tolist(),
            'workspace_xy_mm': workspace.tolist(), 'xy_correction_mm': [0.0, 0.0]}
    if mode == '3':
        plan['xy_correction_profile'] = args.xy_correction
    (scene / 'picking_points' / 'robot_targets.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    return plan


def read_tool_reference(robot, tool_mode):
    tool_id = robot.get_current_tool_id().name
    if not tool_id.startswith(TOOL_PREFIXES[tool_mode]):
        raise ValueError(f'Selected {tool_mode}, but the Ned2 reports {tool_id}.')
    tcp = list(robot.get_tcp())
    if not np.isfinite(tcp).all() or not np.any(tcp[:3]):
        raise ValueError('Verify the attached tool centre point in Studio.')
    return tool_id, tcp


def prepare_observation(robot, args):
    reported_tool = robot.get_current_tool_id().name
    tool_mode = args.tool or next((mode for mode, prefix in TOOL_PREFIXES.items()
                                  if reported_tool.startswith(prefix)), None)
    if tool_mode is None:
        raise ValueError(f'Attach the two-finger gripper or suction tool. The Ned2 reports {reported_tool}.')
    tool_id, tcp = read_tool_reference(robot, tool_mode)
    saved = robot.get_pose_saved(args.observation_pose)
    observation = {'name': args.observation_pose, 'saved': saved, 'tcp': tcp,
                   'tool_id': tool_id, 'mode': tool_mode}
    drop_xyz, _ = pose_xyz_m(robot.get_pose_saved(args.bin_drop_pose), args.bin_drop_pose)
    camera_xyz, _ = pose_xyz_m(saved, args.observation_pose)
    minimum_transfer_z = max(drop_xyz[2], camera_xyz[2]) * 1000
    if minimum_transfer_z > args.transfer_z_mm + 1e-6:
        raise ValueError(f'Transfer Z of {args.transfer_z_mm:g} mm is below a saved pose. '
                         f'{args.observation_pose}: {camera_xyz[2] * 1000:.1f} mm, '
                         f'{args.bin_drop_pose}: {drop_xyz[2] * 1000:.1f} mm.')
    arrival = move_to_observation(robot, observation, stage='Observation pose check', verify_only=True)
    observation['pose'] = (arrival['actual_pose_m_rad'] if arrival['pose_version'] == 1
                           else list(robot.get_pose().to_list()))
    return observation


def capture_frame(robot):
    import cv2

    frame = cv2.imdecode(np.frombuffer(robot.get_img_compressed(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('Could not decode the robot camera frame.')
    return frame


def display_status(frame, lines, window):
    import cv2

    width = max(frame.shape[1], 800)
    view = cv2.copyMakeBorder(frame, 66, 0, 0, width - frame.shape[1],
                              cv2.BORDER_CONSTANT, value=(24, 35, 49))
    for index, line in enumerate(lines):
        cv2.putText(view, line[:120], (10, 20 + 20 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (244, 246, 249), 1, cv2.LINE_AA)
    cv2.imshow(window, view)


def log_unusable(scene, args, selection, key, reason):
    entry = {'workspace': args.workspace, 'detection': int(selection), 'method': POINT_KEYS[key],
             'status': 'unusable', 'reason': reason}
    with (scene / 'picking_points' / 'unusable.jsonl').open('a', encoding='utf-8') as file:
        file.write(json.dumps(entry) + '\n')


def run_loop(robot, model, args, folder, workspace, reference):
    import cv2

    window = 'Ayodele picking trials'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1050, 610)
    mode = args.calibration or ('2' if args.workspace == 'conveyor' and reference is None else '1')
    observation = frozen = plan = selected = scene = corners = last_z = None
    reuse_z = z_ready = False
    capture_after_return = False
    tool_corrections = {}
    prompt_contact_height = partial(read_contact_height, floor_z_mm=args.workspace_floor_mm)
    count = 0
    status = ('Set the observation pose in Studio, then press O to verify it' if workspace is not None
              else 'Preview only: add the conveyor workspace JSON to enable pickup.')
    while True:
        live_frame = None
        if frozen is None:
            try:
                live_frame = capture_frame(robot)
            except Exception as error:
                status = f'Camera unavailable: {error}'
        frame = frozen if frozen is not None else live_frame
        if frame is None:
            frame = np.zeros((360, 800, 3), dtype=np.uint8)
        z_label = f'{last_z:g} mm' if last_z is not None and (reuse_z or z_ready) else 'enter before pick'
        header = f'{args.workspace.title()} | {observation["mode"] if observation else "camera"} | C{mode} | Z: {z_label}'
        display_status(frame, (header, status, 'SPACE capture | 1-3 target | B box / M mask | R reuse Z | Z edit | Q quit'), window)
        key = chr(cv2.waitKey(75) & 255).lower()
        if key in ('q', '\x1b') or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if capture_after_return:
            capture_after_return = False
            if key != 'o':
                key = ' '
        if key == 'o':
            if workspace is None:
                continue
            frozen = plan = selected = last_z = observation = corners = None
            reuse_z = z_ready = False
            try:
                observation = prepare_observation(robot, args)
                status = 'At observation pose. Press SPACE to capture.'
            except Exception as error:
                status = f'Check setup and press O: {error}'
                print(status, flush=True)
            continue
        if key == 'c':
            mode = {'1': '2', '2': '3', '3': '1'}[mode]
            frozen = plan = selected = corners = None
            status = f'{CALIBRATION_MODES[mode]}. Press SPACE to capture.'
            continue
        if key == 'r':
            reuse_z = not reuse_z
            if not reuse_z:
                z_ready = False
            status = 'Z reuse enabled.' if reuse_z else 'A new Z will be requested for each pick.'
            continue
        if key == ' ':
            frozen = plan = selected = None
            try:
                before_capture = None
                if observation is not None:
                    before_capture = verify_pose_and_tool(robot, observation['pose'], observation['tcp'],
                                                          observation['tool_id'], stage='Before capture')
                fresh_capture = capture_frame(robot)
                if before_capture is not None:
                    after_capture = verify_pose_and_tool(robot, observation['pose'], observation['tcp'],
                                                         observation['tool_id'], stage='After capture')
                    print(f'SPACE capture at {observation["name"]}: Z before {before_capture[2] * 1000:.1f} mm, '
                          f'after {after_capture[2] * 1000:.1f} mm.', flush=True)
                    if np.max(np.abs(after_capture[:3] - before_capture[:3])) * 1000 > POSE_POSITION_TOLERANCE_MM:
                        raise RuntimeError('The arm shifted during capture. Check the observation pose before pressing O.')
                count += 1
                scene = folder / f'scene_{count:04d}'
                frozen, detections, points = compare(fresh_capture, model, folder, count, args)
                if not points:
                    status = 'No objects detected. Press SPACE to recapture.'
                    continue
                if observation is None:
                    status = 'Preview only. Press O to prepare pickup.' if workspace is not None else 'Preview only. Workspace JSON needed for pickup.'
                    continue
                if mode == '3' and args.xy_correction_summary is None:
                    tool_mode = observation['mode']
                    if tool_mode not in tool_corrections:
                        z_range_mm = None if tool_corrections else args.xy_correction_z_mm
                        if z_range_mm is None or args.workspace == 'conveyor':
                            display_status(frozen, (header, 'Set up the X/Y correction in the terminal.'), window)
                            cv2.waitKey(1)
                        correction = setup_xy_correction(args, tool_mode, z_range_mm)
                        if correction is None:
                            status = 'Correction setup cancelled. Press SPACE to retry or C to change mode.'
                            continue
                        tool_corrections[tool_mode] = correction
                    args.xy_correction = tool_corrections[tool_mode]
                if args.workspace == 'conveyor' and mode == '1' and reference is None:
                    print('Select the four conveyor markers once to set up automatic tracking.', flush=True)
                    manual_reference = read_marker_corners(fresh_capture, args, '2', None)
                    workspace_transform(manual_reference, workspace)
                    reference = manual_reference
                current_corners = corners
                if mode == '1' or corners is None:
                    current_corners = read_marker_corners(fresh_capture, args, mode, reference)
                plan = map_points(fresh_capture, scene, args, observation, points, detections, current_corners, workspace, mode)
                corners = current_corners
                if args.workspace == 'conveyor' and reference is None:
                    reference = corners
                if len(plan['objects']) == 1:
                    selected = next(iter(plan['objects']))
                    status = f'Object {selected} selected. B box / M mask.'
                else:
                    status = 'Choose a numbered target, then B box / M mask.'
            except Exception as error:
                status = f'Capture or mapping unavailable: {error}'
                print(status, flush=True)
            continue
        if key in OBJECT_KEYS and plan is not None and key in plan['objects']:
            selected = key
            status = f'Object {selected} selected. B box / M mask.'
            continue
        if key in POINT_KEYS:
            if plan is None or selected is None:
                status = 'Capture and select a target before choosing B or M.'
                continue
            item = plan['objects'][selected]
            if POINT_KEYS[key] not in item['targets']:
                reason = item.get('rejected', {}).get(POINT_KEYS[key], 'The point is unavailable.')
                log_unusable(scene, args, selected, key, reason)
                status = f'{reason} Try the other method or recapture.'
                continue
        if key != 'z' and key not in POINT_KEYS:
            continue
        if observation is None:
            status = 'Press O to prepare the attached tool first.'
            continue
        if key == 'z' or last_z is None or not (reuse_z or z_ready):
            display_status(frame, (header, 'Enter pickup Z in the terminal.', 'The cycle starts after a valid Z is entered for B or M.'), window)
            cv2.waitKey(1)
            new_height = prompt_contact_height(observation['pose'][2] * 1000)
            if new_height is not None:
                contact_z_mm = new_height
                last_z = contact_z_mm
                z_ready = True
                status = f'Pickup Z set to {last_z:g} mm.'
            else:
                status = 'Pickup height cancelled.'
                continue
        if key == 'z':
            continue
        log_path = scene / 'picking_points' / 'pickup.json'
        try:
            display_status(frame, (header, f'Picking object {selected}, Z={last_z:g} mm', 'Approach, lift, drop and return'), window)
            cv2.waitKey(1)
            run_pickup(robot, last_z, observation, plan, scene, POINT_KEYS[key], selected, args, {})
        except ValueError as error:
            if not log_path.exists():
                status = f'Pickup blocked: {error}'
                log_unusable(scene, args, selected, key, str(error))
                continue
            status = f'Motion stopped. Check the robot before pressing O: {error}'
            print(status, flush=True)
            observation = corners = last_z = None
            reuse_z = False
        except Exception as error:
            status = f'Motion stopped. Check the robot before pressing O: {error}'
            print(status, flush=True)
            observation = corners = last_z = None
            reuse_z = False
        else:
            status = 'Back at observation pose. Capturing remaining objects.'
            capture_after_return = True
        frozen = plan = selected = None
        z_ready = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', default='192.168.0.104')
    parser.add_argument('--model', type=Path, default=Path(__file__).with_name('best_3.pt'))
    parser.add_argument('--workspace', choices=('fixed', 'conveyor'))
    parser.add_argument('--workspace-json', type=Path,
                        help='Exported workspace JSON with four taught robot XYZ points in meters.')
    parser.add_argument('--calibration', choices=CALIBRATION_MODES)
    parser.add_argument('--xy-correction-summary', type=Path, help='Checkerboard summary.json measured with manual markers.')
    parser.add_argument('--xy-correction-z-mm', type=float, nargs=2, metavar=('MIN', 'MAX'),
                        help='Pickup Z range where the X/Y correction applies, in robot-base mm.')
    parser.add_argument('--tool', choices=TOOL_PREFIXES, help='Check a specific attached gripper instead of detecting its type.')
    parser.add_argument('--image', type=Path, help='Run an offline picking-point preview from a saved image.')
    parser.add_argument('--transfer-z-mm', type=float,
                        help='Lift and transfer height in robot-base mm. Defaults to 285 for fixed or 365 for conveyor.')
    parser.add_argument('--cup-diameter-mm', type=float)
    parser.add_argument('--conf', type=float, default=.25)
    args = parser.parse_args()
    if not 0 < args.conf < 1:
        parser.error('--conf must be between 0 and 1.')
    if args.transfer_z_mm is not None and (not math.isfinite(args.transfer_z_mm) or args.transfer_z_mm <= 0):
        parser.error('--transfer-z-mm must be positive and finite.')
    if args.cup_diameter_mm is not None and not 0 < args.cup_diameter_mm < math.inf:
        parser.error('--cup-diameter-mm must be positive and finite.')
    if args.xy_correction_summary is not None and args.xy_correction_z_mm is None:
        parser.error('--xy-correction-summary requires --xy-correction-z-mm.')
    args.xy_correction = None
    if args.image is None:
        try:
            workspace, args.workspace_floor_mm, reference = workspace_config(args)
            if args.transfer_z_mm is None:
                args.transfer_z_mm = DEFAULT_TRANSFER_Z_MM[args.workspace]
            if args.xy_correction_z_mm is not None:
                args.xy_correction_z_mm = pickup_z_range(args.xy_correction_z_mm)
            if args.workspace == 'conveyor':
                if workspace is None:
                    print('The script could not find the four taught conveyor markers.')
                    entered = input(f'Path to {CONVEYOR_WORKSPACE_NAME}.json (Enter for camera preview only): ').strip().strip('"')
                    if entered:
                        args.workspace_json = Path(entered).expanduser()
                        workspace, args.workspace_floor_mm, reference = workspace_config(args)
                if workspace is not None:
                    print(f'Conveyor workspace loaded: {CONVEYOR_WORKSPACE_NAME} from {args.workspace_json.resolve()}.')
                    print('Stop the belt in Studio before preparing a pick.')
            if workspace is not None:
                print(f'{args.workspace.title()} workspace | Observation pose: {args.observation_pose} '
                      f'| Drop pose: {args.bin_drop_pose} | Transfer Z: {args.transfer_z_mm:g} mm')
            if args.xy_correction_summary is not None:
                args.xy_correction = load_xy_correction(args, args.xy_correction_summary, args.xy_correction_z_mm)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if not args.model.is_file():
        parser.error(f'Model not found: {args.model}. Use --model or place best_3.pt beside the script.')
    import cv2
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(args.model))
    if model.task != 'segment' or {int(k): v for k, v in model.names.items()} != EXPECTED:
        raise ValueError('Expected a segmentation model with plastic, cardboard and metal classes.')
    folder = Path(__file__).resolve().parent / 'lab_model_tests' / (
        datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    )
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {'workspace': args.workspace, 'workspace_json': str(args.workspace_json.resolve()) if args.workspace_json else None,
                'workspace_name': getattr(args, 'workspace_name', None),
                'workspace_points_sha256': getattr(args, 'workspace_points_sha256', None),
                'observation_pose': getattr(args, 'observation_pose', None),
                'bin_drop_pose': getattr(args, 'bin_drop_pose', None), 'transfer_z_mm': args.transfer_z_mm,
                'ultralytics': ultralytics.__version__,
                'model': str(args.model), 'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest()}
    (folder / 'session.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Trial records: {folder}', flush=True)
    if args.image is not None:
        frame = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f'Could not decode {args.image}.')
        compare(frame, model, folder, 1, args)
        return
    from pyniryo import NiryoRobot

    print('O observe | SPACE capture | 1–3 target | B box | M mask | R reuse Z | Z edit | C calibration | Q quit')
    robot = NiryoRobot(args.ip)
    try:
        run_loop(robot, model, args, folder, workspace, reference)
    finally:
        try:
            cv2.destroyAllWindows()
        finally:
            robot.close_connection()


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('Stopped.')
