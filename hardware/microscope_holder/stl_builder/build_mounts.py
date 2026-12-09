"""Build the STLs of the two microscope mounts with the numbers of the .scad files (which stay the source of truth)."""
import math
import sys
import time

from csg import CSG, V, box, cylinder, hex_prism, revolve, thread_rod

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
SEG = 96


def cyl_y(r, y0, y1, x, z, seg=32):   # cylinder along y
    return cylinder(r, y0, y1, seg=seg, axis="y", cx=z, cy=x)


def hex_y(rc, y0, y1, x, z):           # hexagonal prism along y
    return hex_prism(rc, y0, y1, axis="y", cx=z, cy=x)


def flange_plate(plate_r, plate_t, hole_d, cb_d, cb_depth, pcd):
    """The plate of the printed camera mount (endoscope_flange_mount_v4.stl): 63 x 4, M6 clearance, 10.5 x 2 counterbores, no pin."""
    p = cylinder(plate_r, 0, plate_t, seg=SEG)
    for a in (45, 135, 225, 315):
        x, y = pcd / 2 * math.cos(math.radians(a)), pcd / 2 * math.sin(math.radians(a))
        p = p - cylinder(hole_d / 2, -1, plate_t + 1, seg=48, cx=x, cy=y)
        p = p - cylinder(cb_d / 2, plate_t - cb_depth, plate_t + 1, seg=48, cx=x, cy=y)
    return p


def head_room(solid, plate_t, cb_depth, pcd, head_clear_d, head_clear_h):
    """Cut room for the proud M6 heads from whatever stands on the plate over the counterbores."""
    for a in (45, 135, 225, 315):
        x, y = pcd / 2 * math.cos(math.radians(a)), pcd / 2 * math.sin(math.radians(a))
        solid = solid - cylinder(head_clear_d / 2, plate_t, plate_t + head_clear_h, seg=48, cx=x, cy=y)
    return solid


def window(z_centre, ang, w, h, depth):
    """A box from the axis out towards -y, w wide (x), h tall (z), turned to `ang` (270 = -y)."""
    b = box(-w / 2, w / 2, -depth, 0, z_centre - h / 2, z_centre + h / 2)
    return b.rotate_z(ang - 270)


# ------------------------------------------------------------------ model B: two-half shell (microscope_mount_B_clamshell.scad)
def model_b():
    plate_r, plate_t, hole_d, cb_d, cb_depth, pcd, head_clear_d, head_clear_h = 31.5, 4, 6.5, 10.5, 2, 50, 11, 5
    rear_end_r, rear_taper = 11, [[5, 13.5], [24, 17.25]]
    bulb_d, shoulder_z, wheel_d, wheel_end_z, barrel_d, body_len, shell_end_z = 34.5, 54, 32.5, 81, 29, 95, 94
    grip_clr, wheel_clr, bulb_clr, taper_clr, gap, chamfer, wall, cable_gap = 0.1, 0.6, 0.3, 0.5, 0.6, 1, 3.5, 10
    flange_w, flange_t = 14, 7                 # wider than before: the printed bolts are 8 mm
    bolt_major, bolt_minor, pitch, thread_clr, shank_len = 8.0, 6.4, 1.5, 0.3, 16   # printed bolt: 8 x 1.5 trapezoid thread
    head_disc_d, head_disc_h, wing_l, wing_t, wing_h = 14, 4, 24, 4, 8              # wing head, tightened by hand
    cap_hole_d = bolt_major + 0.8              # the bolt passes the cap's flange freely, threads only into the base's
    slot_w, win_w, win_h = 5, 8, 8             # the cable's way out: a 5 slot through the plate, 8 wide up the wall
    buttons, button_w, button_h = [[44, 270], [44, 90]], 12, 12
    wheel_windows, wheel_win_w, wheel_win_h = [[66.5, 270], [66.5, 90]], 22, 22
    fit_test_h = 25

    grip_r, wheel_r, bulb_r = barrel_d / 2 + grip_clr, wheel_d / 2 + wheel_clr, bulb_d / 2 + bulb_clr
    R_out = bulb_r + wall
    Z_rear, Z_shoul, Z_grip, Z_top = plate_t + cable_gap, plate_t + cable_gap + shoulder_z, plate_t + cable_gap + wheel_end_z, plate_t + cable_gap + shell_end_z
    bolt_zs = [plate_t + 16, Z_rear + 66, Z_top - 7]
    bolt_x = R_out - 1 + flange_w / 2 + 0.5
    print(f"B: lens {Z_rear + body_len} below the flange; shell to Z {Z_top}; bores bulb {2*bulb_r:.1f} wheel {2*wheel_r:.1f} grip {2*grip_r:.1f}; bolts at Z {bolt_zs}, x +-{bolt_x}")

    z_lo = plate_t - 0.5                       # the shell starts inside the plate, so the union overlaps
    bore_prof = [(0, z_lo - 1), (bulb_r, z_lo - 1), (bulb_r, plate_t), (rear_end_r + taper_clr, Z_rear)]
    bore_prof += [(r + taper_clr, Z_rear + z) for z, r in rear_taper]
    bore_prof += [(bulb_r, Z_shoul), (wheel_r, Z_shoul + chamfer), (wheel_r, Z_grip), (grip_r, Z_grip + chamfer),
                  (grip_r, Z_top + 1), (0, Z_top + 1)]

    t = time.time()
    shell = cylinder(R_out, z_lo, Z_top, seg=SEG)
    for s in (-1, 1):                          # the flange blocks get their holes first, then join the shell
        x0 = R_out - 1 if s > 0 else -(R_out - 1 + flange_w)
        blk = box(x0, x0 + flange_w + 1, -flange_t, flange_t, z_lo, Z_top)
        for z in bolt_zs:
            x = s * bolt_x
            blk = blk - thread_rod(bolt_major / 2 + thread_clr, bolt_minor / 2 + thread_clr, pitch, -flange_t - 1, 0.5, seg=24, spp=6, axis="y", cx=z, cy=x)
            blk = blk - cyl_y(cap_hole_d / 2, -0.5, flange_t + 1, x, z)
        print(f"  flange block {s:+d}: {len(blk.polys)} polys, {time.time()-t:.0f}s")
        shell = shell | blk
    shell = shell - revolve(bore_prof, seg=SEG)
    depth = R_out + flange_w + 2
    print(f"  shell with flanges and bore: {len(shell.polys)} polys, {time.time()-t:.0f}s")
    shell = shell - box(-win_w / 2, win_w / 2, -(R_out + 2), 0, z_lo - 1, plate_t + cable_gap + win_h)
    for z, ang in buttons:
        shell = shell - window(Z_rear + z, ang, button_w, button_h, depth)
    for z, ang in wheel_windows:
        shell = shell - window(Z_rear + z, ang, wheel_win_w, wheel_win_h, depth)
    print(f"  shell built in {time.time()-t:.1f}s, {len(shell.polys)} polys")

    base_half = shell & box(-100, 100, -200, -gap / 2, z_lo - 1, Z_top + 2)
    cap_half = shell & box(-100, 100, gap / 2, 200, plate_t, Z_top + 2)
    plate = flange_plate(plate_r, plate_t, hole_d, cb_d, cb_depth, pcd)
    plate = plate - box(-slot_w / 2, slot_w / 2, -(plate_r + 1), -5, -1, plate_t + 1)   # the cable slot, like the camera mount's
    base = head_room(plate | base_half, plate_t, cb_depth, pcd, head_clear_d, head_clear_h)
    cap_half = head_room(cap_half, plate_t, cb_depth, pcd, head_clear_d, head_clear_h)
    print(f"  base {len(base.polys)} polys, volume {base.volume():.0f} mm3; cap {len(cap_half.polys)} polys, volume {cap_half.volume():.0f} mm3")

    # the printed bolt, head down on the bed: a wing head and the threaded shank
    head = cylinder(head_disc_d / 2, 0, head_disc_h, seg=48) | box(-wing_l / 2, wing_l / 2, -wing_t / 2, wing_t / 2, 0, wing_h)
    bolt = head | thread_rod(bolt_major / 2, bolt_minor / 2, pitch, head_disc_h - 0.5, head_disc_h + shank_len)
    print(f"  bolt {len(bolt.polys)} polys, {head_disc_h + shank_len} tall")

    cap_on_bed = cap_half.translate(0, 0, -plate_t)
    bolts = CSG.concat(*[bolt.rotate_z(90).translate(-40 + 16 * i, -(plate_r + 17), 0) for i in range(6)])
    print_layout = CSG.concat(base, cap_on_bed.translate(plate_r + R_out + flange_w + 8, 0, 0), bolts)
    fit = (base_half & box(-100, 100, -100, 100, Z_top - fit_test_h, Z_top + 1)).translate(0, 0, -(Z_top - fit_test_h))
    both = CSG.concat(base, cap_half)
    return {"microscope_mount_B_print_all": print_layout, "microscope_mount_B_base": base, "microscope_mount_B_cap": cap_on_bed,
            "microscope_mount_B_bolt": bolt, "microscope_mount_B_fit_test": fit, "microscope_mount_B_assembled_view": both}


# ------------------------------------------------------------------ model A: one piece through the plate (microscope_mount_A_through_plate.scad)
def model_a():
    plate_r, plate_t, hole_d, cb_d, cb_depth, pcd, head_clear_d, head_clear_h = 31.5, 4, 6.5, 10.5, 2, 50, 11, 5
    bulb_d, wheel_d, body_len, shoulder_z = 34.5, 32.5, 95, 54
    entry_clr, sleeve_clr, press, press_z, press_len = 0.5, 0.15, 0.0, 40, 10
    lip_d, lip_h, chamfer, hole_chamfer, wall, cable_gap = wheel_d + 1, 2, 1, 1.5, 3.5, 10
    slot_w, win_w, win_h = 5, 8, 18
    buttons, button_w, button_h = [[44, 270], [44, 90]], 12, 12
    fit_test_h = 25

    entry_r, sleeve_r, press_r, lip_r = bulb_d / 2 + entry_clr, bulb_d / 2 + sleeve_clr, (bulb_d + press) / 2, lip_d / 2
    R_out = entry_r + wall
    Z_rear = plate_t + cable_gap
    Z_full, Z_press, Z_shoul = Z_rear + 24, Z_rear + press_z, Z_rear + shoulder_z
    Z_top = Z_shoul + lip_h
    print(f"A: lens {Z_rear + body_len} below the flange; sleeve to Z {Z_top}; hole {2*entry_r:.1f} sleeve {2*sleeve_r:.1f} press {2*press_r:.1f} lip {lip_d:.1f}")

    bore_prof = [(0, -1), (entry_r + hole_chamfer + 1, -1), (entry_r, hole_chamfer), (entry_r, Z_full - chamfer),
                 (sleeve_r, Z_full), (sleeve_r, Z_press - chamfer), (press_r, Z_press), (press_r, Z_press + press_len),
                 (sleeve_r, Z_press + press_len + 0.5), (sleeve_r, Z_shoul), (lip_r, Z_shoul + chamfer),
                 (lip_r, Z_top + 1), (0, Z_top + 1)]
    t = time.time()
    plate = flange_plate(plate_r, plate_t, hole_d, cb_d, cb_depth, pcd)
    body = plate | cylinder(R_out, plate_t - 0.5, Z_top, seg=SEG)
    body = body - revolve(bore_prof, seg=SEG)
    body = head_room(body, plate_t, cb_depth, pcd, head_clear_d, head_clear_h)
    body = body - box(-win_w / 2, win_w / 2, -(R_out + 2), 0, plate_t - 0.5, plate_t + win_h)
    body = body - box(-slot_w / 2, slot_w / 2, -(plate_r + 1), 0, -1, plate_t + 1)   # the cable slot through the plate, like the camera mount's
    for z, ang in buttons:
        body = body - window(Z_rear + z, ang, button_w, button_h, R_out + 2)
    print(f"  body built in {time.time()-t:.1f}s, {len(body.polys)} polys, volume {body.volume():.0f} mm3")
    fit = (body & box(-100, 100, -100, 100, Z_top - fit_test_h, Z_top + 1)).translate(0, 0, -(Z_top - fit_test_h))
    return {"microscope_mount_A_through_plate": body, "microscope_mount_A_fit_test": fit}


if __name__ == "__main__":
    import threading
    threading.stack_size(512 * 1024 * 1024)
    results = {}
    which = sys.argv[2] if len(sys.argv) > 2 else "AB"

    def run():
        if "B" in which: results.update(model_b())
        if "A" in which: results.update(model_a())

    th = threading.Thread(target=run)
    th.start(); th.join()
    for name, solid in results.items():
        n = solid.write_stl(f"{OUT}/{name}.stl", name.encode())
        (x0, x1), (y0, y1), (z0, z1) = solid.bbox()
        print(f"{name}.stl: {n} triangles, {x1-x0:.1f} x {y1-y0:.1f} x {z1-z0:.1f} mm, volume {solid.volume()/1000:.1f} cm3")
