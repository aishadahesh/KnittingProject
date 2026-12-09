// UR5e tool-flange mount for the USB microscope, design B - two-half shell gripping the narrow barrel, bolted
// together after printing. Microscope on the tool axis, lens down, the clear cap REMOVED.
//
// The shell is split along the axis into two halves. The lower half ("base") is one piece with the flange plate;
// the upper half ("cap") is held to it by six PRINTED bolts through flanges on either side. Inside, the bore is a cast of
// the microscope itself, from the measured outline below: the tapered rear end, the bulb, the step of its
// shoulder, the focus wheel (with enough room to turn) and the gripping bore round the fixed black barrel between
// the wheel and the lens end (32 wide, 20 long, hard, nothing on it to press). The halves stop 0.6 mm short of
// each other, so the bolts close them onto the barrel. The step stops the body sliding towards the flange, the
// grip stops it sliding towards the lens, and the cast keeps it from rocking.
// Windows: one at the focus wheel in each half, so it can be turned in place; one at each button on the bulb;
// the cable window at the back, in the base.
//
// The flange plate is the one of the printed camera mount (endoscope_flange_mount_v4.stl, measured 2026-11-30):
// 63 face, 4 thick, 4 x M6 clearance 6.5 on the 50 circle with 10.5 x 2 counterbores, no pin hole. The same M6
// screws as the camera mount. Their heads stand 4 mm proud of the plate, so the shell's foot has four notches
// for them (head_clear_d, head_clear_h).
// part = "print" puts both halves on the bed side by side, standing on their flange-side ends, as ONE STL for one
// print job; they come off the bed as two pieces that the screws join. No supports, 25 % infill with 4 perimeters,
// PETG or ABS. Units: mm.
//
// Before printing all of it, set part = "fit_test": a 25 mm slice of the base's end with the wheel chamber's step
// and the gripping half-round. Lay the microscope in it: the barrel should fill the half-round, the wheel should
// turn free in its chamber, and the bulb's shoulder should land on the step.
//
// The microscope, with the clear cap removed, from the rear end: bulb 0-54, 34.5 wide (*), tapering towards the
// cable end; a step down at 54; knurled focus wheel 54-78 (*) and the 40X-1000X ring to 81; the narrow fixed
// barrel 81-95, 29 wide (caliper, 2026-11-29; the body is 95 long without the cap), the lens in its front face;
// ZOOM button on the bulb at ~44; SNAP
// button position (*) still to be measured; cable straight out of the rear end. (*) = read off photos, not yet
// measured with the caliper; the barrel came out 3 mm less than the photos suggested, so treat these the same way.
//
// Assembly: bolt the base to the flange with the camera mount's four M6 socket heads. Lay the microscope in the
// base, cable end towards the plate, barrel in the narrow half-round, buttons in their windows; lead the cable out
// through the slot in the plate and the window above it. Put the cap on and tighten the six printed wing bolts
// evenly by hand until the body no longer turns. Set the focus through the wheel windows, then lock the
// wheel with a drop of glue: a wheel that has turned is what moved the focus last time.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "print";  // "print" - both halves and the six bolts on the bed, ONE print job (export this STL);
                 // "base" / "cap" / "bolt" - one piece alone; "both" - assembled, to look at; "fit_test"

plate_r     = 31.5;   // the plate of the printed camera mount, endoscope_flange_mount_v4.stl
plate_t     = 4;
hole_d      = 6.5;
cb_d        = 10.5;
cb_depth    = 2;
pcd         = 50;
head_clear_d = 11;    // room for the M6 heads, which stand 4 mm proud of the plate, where they meet the shell's foot
head_clear_h = 5;

// The microscope's outline, from the rear end: [z, radius]. Straight lines between the points. Edit these if a
// caliper says otherwise; the bore follows them, plus the clearances below.
rear_end_r  = 11;     // the rear end's radius, where the cable comes out
rear_taper  = [[5, 13.5], [24, 17.25]];   // the taper from the rear end out to the bulb's full width
bulb_d      = 34.5;   // the rear bulb
shoulder_z  = 54;     // from the rear end to the step down from the bulb
wheel_d     = 32.5;   // (*) the focus wheel, from shoulder_z to wheel_end_z, with the 40X-1000X ring in front of it
wheel_end_z = 81;     // from the rear end to where the 40X-1000X ring ends and the narrow barrel starts
barrel_d    = 29;     // the narrow fixed barrel between the 40X-1000X ring and the lens end: the gripped part (caliper, 2026-11-29)
body_len    = 95;     // rear end to the front of the barrel, the clear cap removed (caliper, 2026-11-29: "about 9.5 cm")
shell_end_z = 94;     // from the rear end to the shell's end: 1 mm short of the lens end

grip_clr    = 0.1;    // radial clearance of the gripping bore round the barrel (the gap closes it tighter)
wheel_clr   = 0.6;    // radial clearance round the wheel: it must turn
bulb_clr    = 0.3;    // radial clearance round the bulb
taper_clr   = 0.5;    // radial clearance round the tapered rear end (the least certain of the measurements)
gap         = 0.6;    // the halves stop this short of each other: the bolts close them onto the barrel
chamfer     = 1;      // lead-ins at the steps, so the roofs print without support
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end: the bore widens down to the plate so the cable can turn

flange_w    = 14;     // the flanges, wide enough for the 8 mm printed bolts
flange_t    = 7;
// Printed bolts (part = "bolt", six of them): 8 x 1.5 trapezoid thread, wing head for finger tightening. They pass
// through a clearance hole in the cap's flange and screw into a thread cut in the base's flange. PETG.
bolt_major  = 8;
bolt_minor  = 6.4;
pitch       = 1.5;
thread_clr  = 0.3;    // radial clearance of the threaded hole
shank_len   = 16;     // 7 cap flange + 0.6 gap + 7 base flange, and 1.4 to spare
cap_hole_d  = bolt_major + 0.8;
head_disc_d = 14;  head_disc_h = 4;  wing_l = 24;  wing_t = 4;  wing_h = 8;

slot_w      = 5;      // the cable slot through the plate, towards -y, like the camera mount's (the cable is laid in sideways)
win_w       = 8;      // the window continuing up the base's wall from the slot
win_h       = 8;
buttons     = [[44, 270], [44, 90]];   // [z from the rear end, angle]; 270 = base side, 90 = cap side. (*) SNAP
button_w    = 12;
button_h    = 12;
wheel_windows = [[66.5, 270], [66.5, 90]];   // [z to the wheel's middle, angle]: one in each half, the wheel spans 54-79
wheel_win_w   = 22;
wheel_win_h   = 22;
fit_test_h  = 25;

$fn = 120;

grip_r   = barrel_d / 2 + grip_clr;
wheel_r  = wheel_d / 2 + wheel_clr;
bulb_r   = bulb_d / 2 + bulb_clr;
R_out    = bulb_r + wall;
Z_rear   = plate_t + cable_gap;
Z_shoul  = Z_rear + shoulder_z;
Z_grip   = Z_rear + wheel_end_z;
Z_top    = Z_rear + shell_end_z;
bolt_zs  = [plate_t + 16, Z_rear + 66, Z_top - 7];
bolt_x   = R_out - 1 + flange_w / 2 + 0.5;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("shell height above the plate: ", Z_top - plate_t, " mm; bores: bulb ", 2 * bulb_r, ", wheel ", 2 * wheel_r, ", grip ", 2 * grip_r));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
        translate([-slot_w / 2, -(plate_r + 1), -1]) cube([slot_w, plate_r - 4, plate_t + 2]);   // the cable slot
    }

// A single-start trapezoid thread: a cam-shaped section swept with a twist of one turn per pitch.
function thread_r(r_major, r_minor, p) = r_minor + (r_major - r_minor) * min(1, max(0, ((1 - 2 * abs(p - 0.5)) - 0.2) / 0.6));
module thread(r_major, r_minor, pitch, length)
    linear_extrude(height = length, twist = -360 * length / pitch, slices = ceil(length / pitch * 24), convexity = 10)
        polygon([for (i = [0 : 47]) let(a = i * 7.5, r = thread_r(r_major, r_minor, i / 48)) [r * cos(a), r * sin(a)]]);

module bolt() {   // head down on the bed
    cylinder(d = head_disc_d, h = head_disc_h);
    translate([-wing_l / 2, -wing_t / 2, 0]) cube([wing_l, wing_t, wing_h]);
    translate([0, 0, head_disc_h - 0.5]) thread(bolt_major / 2, bolt_minor / 2, pitch, shank_len + 0.5);
}

// Room for the four M6 heads above the plate (they stand 4 mm proud of it), cut from whatever stands on it there.
module head_room()
    for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, plate_t - 0.01])
        cylinder(d = head_clear_d, h = head_clear_h + 0.01);

// The cast of the microscope, from the plate up: a cone closing from the bulb's width at the plate to the rear
// end's size at the rear end (room for the cable), the tapered rear end, the bulb, the shoulder's step, the
// wheel, the step to the barrel, the gripping bore.
module bore()
    rotate_extrude() polygon(concat(
        [[0, plate_t - 0.01], [bulb_r, plate_t - 0.01], [rear_end_r + taper_clr, Z_rear]],
        [for (p = rear_taper) [p[1] + taper_clr, Z_rear + p[0]]],
        [[bulb_r, Z_shoul], [wheel_r, Z_shoul + chamfer], [wheel_r, Z_grip], [grip_r, Z_grip + chamfer],
         [grip_r, Z_top + 1], [0, Z_top + 1]]));

module flanges()
    for (s = [-1, 1])
        translate([s > 0 ? R_out - 1 : -(R_out - 1 + flange_w), -flange_t, plate_t])
            cube([flange_w + 1, 2 * flange_t, Z_top - plate_t]);

module bolt_holes()
    for (s = [-1, 1], z = bolt_zs) translate([s * bolt_x, 0, z]) {
        translate([0, 0.5, 0]) rotate([90, 0, 0]) thread(bolt_major / 2 + thread_clr, bolt_minor / 2 + thread_clr, pitch, flange_t + 1.5);  // threaded, base side
        translate([0, flange_t + 1, 0]) rotate([90, 0, 0]) cylinder(d = cap_hole_d, h = flange_t + 1.5);   // clearance, cap side
    }

module window(z, ang, w, h)
    rotate(ang - 270) translate([-w / 2, -(R_out + flange_w + 2), Z_rear + z - h / 2]) cube([w, R_out + flange_w + 2, h]);

module shell()
    difference() {
        union() {
            translate([0, 0, plate_t - 0.01]) cylinder(r = R_out, h = Z_top - plate_t + 0.01);
            flanges();
        }
        bore();
        bolt_holes();
        translate([-win_w / 2, -(R_out + 2), plate_t - 1]) cube([win_w, R_out + 2, cable_gap + win_h + 1]);
        for (b = buttons) window(b[0], b[1], button_w, button_h);
        for (w = wheel_windows) window(w[0], w[1], wheel_win_w, wheel_win_h);
    }

module half(s)   // s = -1: the base's half (y < -gap/2); s = 1: the cap's half (y > gap/2)
    intersection() {
        shell();
        translate([-100, s > 0 ? gap / 2 : -200 - gap / 2, -1]) cube([200, 200, Z_top + 2]);
    }

module base() difference() { union() { plate(); half(-1); } head_room(); }
module cap() difference() { half(1); head_room(); }

if (part == "print") {                                        // one job: base, cap on its ring end, six bolts
    base();
    translate([plate_r + R_out + flange_w + 8, 0, -plate_t]) cap();
    for (i = [0 : 5]) translate([-40 + 16 * i, -(plate_r + 17), 0]) rotate(90) bolt();
}
else if (part == "bolt") bolt();
else if (part == "base") base();
else if (part == "cap") translate([0, 0, -plate_t]) cap();   // its bottom ring on the bed
else if (part == "fit_test")
    translate([0, 0, -(Z_top - fit_test_h)])
        intersection() { half(-1); translate([-100, -100, Z_top - fit_test_h]) cube([200, 200, fit_test_h + 1]); }
else { base(); cap(); }
