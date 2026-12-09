// UR5e tool-flange mount for the USB microscope, v3 - clamshell that grips the narrow barrel. Lens down, on the axis.
//
// v3 over v2: the halves grip the microscope where it is narrowest and hardest, the fixed black barrel between the
// focus wheel and the clear cap (32 wide, ~20 long, nothing on it to press). Behind it the shell is only a loose
// sleeve: a chamber round the focus wheel that must not touch it, and a chamber round the rear bulb, whose shoulder
// lands on the step between the two chambers, so the body cannot slide towards the flange, and cannot slide
// towards the lens because the barrel is gripped. Two halves split along the axis (the bulb cannot pass a 32 bore,
// and the plate blocks the other end): the lower half ("base") is one piece with the flange plate, the upper half
// ("cap") bolts on with six M3s through side flanges. The halves stop 0.6 mm short of each other, so the bolts
// close them onto the barrel.
//
// Same flange plate as the endoscope mounts. Print both parts standing on their flange-side end, no supports,
// 25 % infill with 4 perimeters, PETG or ABS. Units: mm.
//
// Before printing all of it, set part = "fit_test": a 25 mm slice of the base's end with the wheel chamber's step
// and the gripping half-round. Lay the microscope in it: the barrel should fill the half-round, the wheel should turn
// free in its chamber, and the bulb's shoulder should land on the step.
//
// The microscope (measured 2026-11-26 from caliper photos): 114.5 from the clear cap's rim to the rear end. From
// the rear end: bulb 0-54, 34.5 wide, tapering towards the cable end; a step down to 32 at 54; knurled focus wheel
// 54-79; fixed black barrel 79-99, 32 wide; clear cap 99-114.5 (cone, 32 at its base, 25 at the rim); ZOOM button
// at ~44 from the rear; SNAP button position (*) still to be measured; cable straight out of the rear end.
//
// Assembly: bolt the base to the flange (M6 x 12 socket heads, from the pocket side). Lay the microscope in the
// base, cable end towards the plate, barrel in the narrow half-round, ZOOM button in its window; lead the cable
// out through the low side window. Put the cap on and tighten the six M3 x 20 (nuts in the hex pockets on the
// base's flanges) evenly until the body no longer turns by hand. Lock the focus wheel with a drop of glue once the
// focus is set: a wheel that has turned is what moved the focus last time.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "both";   // "base" - plate + lower half; "cap" - upper half; "both" - assembled, to look at; "fit_test"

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
wheel_d     = 32.5;   // (*) the focus wheel; its chamber is wheel_d + 2 * wheel_clr and must not touch it
body_len    = 114.5;  // rear end to the cap's rim, which is the lens face for our purposes
shoulder_z  = 54;     // from the rear end to the step down from the bulb
wheel_end_z = 79;     // from the rear end to where the wheel ends and the barrel starts
cap_z       = 99;     // from the rear end to the cap's base: the shell ends here
grip_clr    = 0.1;    // radial clearance of the gripping bore round the barrel (the gap closes it tighter)
wheel_clr   = 0.6;    // radial clearance round the wheel
bulb_clr    = 0.75;   // radial clearance round the bulb: a loose sleeve, nothing presses the buttons
gap         = 0.6;    // the halves stop this short of each other: the bolts close them onto the barrel
chamfer     = 1;      // lead-ins at the steps, so the roofs print without support
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end: room for the cable to turn 90 deg out of the side window

flange_w    = 10;
flange_t    = 7;
bolt_d      = 3.4;
nut_d       = 6.6;
nut_depth   = 2.8;
head_d      = 6.4;
head_depth  = 3;

win_w       = 10;     // the cable window, towards -y, in the base
win_h       = 8;
buttons     = [[44, 270], [44, 90]];   // [z from the rear end, angle]; 270 = base side, 90 = cap side. (*) SNAP
button_w    = 12;
button_h    = 12;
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
bolt_zs  = [plate_t + 16, Z_rear + 66, Z_top - 7];
bolt_x   = R_out + flange_w / 2 - 0.5;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("holder height above the plate: ", Z_top - plate_t, " mm; bores: bulb ", 2 * bulb_r, ", wheel ", 2 * wheel_r, ", grip ", 2 * grip_r));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
        rotate(pin_angle) translate([pcd / 2, 0, -1]) cylinder(d = pin_d, h = pin_depth + 1);
    }

// Bulb chamber, step, wheel chamber, step, gripping bore.
module bore()
    rotate_extrude() polygon([
        [0, plate_t - 0.01], [bulb_r, plate_t - 0.01], [bulb_r, Z_shoul], [wheel_r, Z_shoul + chamfer],
        [wheel_r, Z_grip], [grip_r, Z_grip + chamfer], [grip_r, Z_top + 1], [0, Z_top + 1]]);

module flanges()
    for (s = [-1, 1])
        translate([s > 0 ? R_out - 1 : -(R_out - 1 + flange_w), -flange_t, plate_t])
            cube([flange_w + 1, 2 * flange_t, Z_top - plate_t]);

module bolt_holes()
    for (s = [-1, 1], z = bolt_zs) translate([s * bolt_x, 0, z]) {
        rotate([90, 0, 0]) cylinder(d = bolt_d, h = 2 * flange_t + 2, center = true);
        translate([0, -flange_t + nut_depth, 0]) rotate([90, 0, 0]) cylinder(d = nut_d, h = nut_depth + 1, $fn = 6);
        translate([0, flange_t + 1, 0]) rotate([90, 0, 0]) cylinder(d = head_d, h = head_depth + 1);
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
        translate([-win_w / 2, -(R_out + 2), plate_t]) cube([win_w, R_out + 2, cable_gap + win_h]);
        for (b = buttons) window(b[0], b[1], button_w, button_h);
    }

module half(s)   // s = -1: the base's half (y < -gap/2); s = 1: the cap's half (y > gap/2)
    intersection() {
        shell();
        translate([-100, s > 0 ? gap / 2 : -200 - gap / 2, -1]) cube([200, 200, Z_top + 2]);
    }

module base() { plate(); half(-1); }
module cap() half(1);

if (part == "base") base();
else if (part == "cap") translate([0, 0, -plate_t]) cap();
else if (part == "fit_test")
    translate([0, 0, -(Z_top - fit_test_h)])
        intersection() { half(-1); translate([-100, -100, Z_top - fit_test_h]) cube([200, 200, fit_test_h + 1]); }
else { base(); cap(); }
