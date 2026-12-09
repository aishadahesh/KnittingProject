// UR5e tool-flange mount for the USB microscope, v4 - ONE PIECE, open along one side, gripping the narrow barrel.
// Lens down, on the tool axis.
//
// v4 over v3: no halves. The sleeve is open along its +y side for its whole length, like a U-channel, so the
// microscope is laid into it sideways. Three bores, from the flange down: a loose channel for the rear bulb, a
// loose channel for the focus wheel (it must turn free), and at the end a C-shaped clip round the fixed black
// barrel between the wheel and the clear cap (32 wide, 20 long, nothing on it to press). The clip's mouth is a
// little narrower than the barrel, so the printed arms spring open as the barrel is pressed in and snap round
// it; one M3 across the lugs at the mouth then closes it tight. The step between the bulb's channel and the
// wheel's carries the bulb's shoulder, so the body cannot slide towards the flange, and the clip stops it sliding
// towards the lens.
//
// Same flange plate as the endoscope mounts. Print standing on the flange face, no supports, 25 % infill with
// 4 perimeters, PETG (it springs; ABS is fine, PLA is brittle for the snap). Units: mm.
//
// Before printing all of it, set part = "fit_test": the last 25 mm, with the wheel chamber's step and the clip.
// Press the barrel into the clip: it should snap in with firm thumb pressure and not fall out, the wheel should
// turn free in its chamber, and the bulb's shoulder should land on the step. If the snap is too hard, raise
// `mouth`; too soft, lower it.
//
// The microscope (measured 2026-11-26 from caliper photos): 114.5 from the clear cap's rim to the rear end. From
// the rear end: bulb 0-54, 34.5 wide, tapering towards the cable end; a step down to 32 at 54; knurled focus wheel
// 54-79; fixed black barrel 79-99, 32 wide; clear cap 99-114.5 (cone, 32 at its base, 25 at the rim); ZOOM and
// SNAP buttons on the bulb; cable straight out of the rear end.
//
// Assembly: bolt the plate to the flange (M6 x 12 socket heads, from the sleeve side). Lay the microscope into
// the open side, cable end towards the plate, buttons facing the open side, and press the barrel into the clip
// until it snaps; lead the cable out through the low window at the back. Fit the M3 x 30 across the lugs (nut in
// the hex pocket) and tighten until the body no longer turns by hand. Lock the focus wheel with a drop of glue
// once the focus is set: a wheel that has turned is what moved the focus last time.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "mount";   // "mount", or "fit_test": the last 25 mm with the step and the clip

plate_r     = 31.5;
plate_t     = 12;
hole_d      = 6.5;
cb_d        = 11;
cb_depth    = 6;
pcd         = 50;
pin_d       = 6.2;
pin_depth   = 7;
pin_angle   = 0;

barrel_d    = 32;     // (*) the fixed barrel between the wheel and the cap: the gripped part
bulb_d      = 34.5;   // the rear bulb
wheel_d     = 32.5;   // (*) the focus wheel; its chamber must not touch it
body_len    = 114.5;  // rear end to the cap's rim, which is the lens face for our purposes
shoulder_z  = 54;     // from the rear end to the step down from the bulb
wheel_end_z = 79;     // from the rear end to where the wheel ends and the barrel starts
cap_z       = 99;     // from the rear end to the cap's base: the sleeve ends here
grip_clr    = 0.1;    // radial clearance of the clip's bore round the barrel
wheel_clr   = 0.6;    // radial clearance round the wheel
bulb_clr    = 0.75;   // radial clearance round the bulb: loose, nothing presses the buttons
mouth       = 30.5;   // the clip's opening: 1.5 less than the barrel = 0.75 of spring per arm. 32.5 = no snap
chamfer     = 1;      // lead-ins at the steps, so the roofs print without support
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end: room for the cable to turn 90 deg out of the back window

lug_t       = 6;      // the lugs at the clip's mouth: thickness along x, each
lug_len     = 12;     // how far they reach out along +y
bolt_d      = 3.4;
nut_d       = 6.6;
nut_depth   = 2.8;
head_d      = 6.4;
head_depth  = 3;

win_w       = 10;     // the cable window, towards -y (the closed back)
win_h       = 8;
fit_test_h  = 25;

$fn = 120;

grip_r   = barrel_d / 2 + grip_clr;
wheel_r  = wheel_d / 2 + wheel_clr;
bulb_r   = bulb_d / 2 + bulb_clr;
R_out    = bulb_r + wall;
Z_rear   = plate_t + cable_gap;
Z_shoul  = Z_rear + shoulder_z;
Z_grip   = Z_rear + wheel_end_z;
Z_top    = Z_rear + cap_z;
bulb_open  = bulb_d + 2 * bulb_clr;    // the channel's opening at the bulb: it slides in sideways
wheel_open = wheel_d + 2 * wheel_clr;
lug_y0   = sqrt(grip_r * grip_r - (mouth / 2) * (mouth / 2)) + 0.5;   // the lugs start just past the barrel's edge
bolt_z   = (Z_grip + chamfer + Z_top) / 2;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("holder height above the plate: ", Z_top - plate_t, " mm; bores: bulb ", 2 * bulb_r, ", wheel ", 2 * wheel_r, ", clip ", 2 * grip_r, ", mouth ", mouth));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
        rotate(pin_angle) translate([pcd / 2, 0, -1]) cylinder(d = pin_d, h = pin_depth + 1);
    }

module bore()
    rotate_extrude() polygon([
        [0, plate_t - 0.01], [bulb_r, plate_t - 0.01], [bulb_r, Z_shoul], [wheel_r, Z_shoul + chamfer],
        [wheel_r, Z_grip], [grip_r, Z_grip + chamfer], [grip_r, Z_top + 1], [0, Z_top + 1]]);

// The open side: a slab towards +y, as wide as each section needs.
module opening(w, z0, z1) translate([-w / 2, 0, z0]) cube([w, R_out + lug_len + 2, z1 - z0]);

module lugs()
    for (s = [-1, 1]) translate([s > 0 ? mouth / 2 : -(mouth / 2 + lug_t), lug_y0, Z_grip + chamfer])
        cube([lug_t, lug_len, Z_top - Z_grip - chamfer]);

module lug_bolt() translate([0, lug_y0 + lug_len / 2, bolt_z]) {
    rotate([0, 90, 0]) cylinder(d = bolt_d, h = mouth + 2 * lug_t + 2, center = true);
    translate([-(mouth / 2 + lug_t) - 1, 0, 0]) rotate([0, 90, 0]) cylinder(d = nut_d, h = nut_depth + 1, $fn = 6);
    translate([mouth / 2 + lug_t - head_depth, 0, 0]) rotate([0, 90, 0]) cylinder(d = head_d, h = head_depth + 1);
}

module sleeve()
    difference() {
        union() {
            translate([0, 0, plate_t - 0.01]) cylinder(r = R_out, h = Z_top - plate_t + 0.01);
            lugs();
        }
        bore();
        opening(bulb_open, plate_t - 1, Z_shoul + chamfer);
        opening(wheel_open, Z_shoul + chamfer, Z_grip + chamfer);
        opening(mouth, Z_grip + chamfer, Z_top + 1);
        lug_bolt();
        translate([-win_w / 2, -(R_out + 2), plate_t]) cube([win_w, R_out + 2, cable_gap + win_h]);
    }

if (part == "fit_test")
    translate([0, 0, -(Z_top - fit_test_h)])
        intersection() { sleeve(); translate([-100, -100, Z_top - fit_test_h]) cube([200, 200, fit_test_h + 1]); }
else { plate(); sleeve(); }
