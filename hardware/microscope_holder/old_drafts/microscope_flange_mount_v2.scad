// UR5e tool-flange mount for the USB microscope, v2 - a clamshell with a shouldered bore. Microscope on the tool
// axis, lens down.
//
// v2 over v1 (the split clamp): the holder no longer relies on friction. The microscope's rear bulb (34.5 wide) is
// wider than the barrel and the focus wheel in front of it (32), so the bore is a round pocket for the bulb with a
// lip at its mouth that is only 32.6 wide: the bulb's shoulder sits on the lip and the body cannot slide out along
// its axis however loose the clamp is. Because the bulb cannot pass that lip, the pocket is two half-shells split
// along the axis: the lower half ("base") is one piece with the flange plate, the upper half ("cap") bolts onto it
// with four M3s through flanges on either side. The halves are cut 0.6 mm short of each other, so the bolts close
// them onto the body with a light squeeze: that is what stops it turning.
//
// Same flange plate as the endoscope mounts (63 face, 12 thick, 4 x M6 counterbored on the 50 circle, the 6 pin).
// Print both parts standing on their flange-side end (the face that meets the robot, or the cap's bottom ring), no
// supports, 25 % infill with 4 perimeters, PETG or ABS (not PLA: it creeps under the bolts). Units: mm.
//
// Before printing all of it, set part = "fit_test" and print the 16 mm slice of the base's pocket with the lip: lay
// the microscope in it and see that the bulb fills the half-round and its shoulder lands on the lip.
//
// The microscope (measured 2026-11-26 from caliper photos): 114.5 from the clear cap's rim to the rear end. From
// the rear end: bulb 0-54, 34.5 wide, cylindrical from ~24 to 54 and tapering towards the cable end; a ~2 mm flat
// ring and a step down to 32 at 54; knurled focus wheel 54-79; fixed black barrel 79-99; clear cap 99-114.5 (cone,
// 32 at its base, 25 at the rim); ZOOM button at ~44 from the rear; SNAP button position (*) still to be measured;
// cable straight out of the rear end.
//
// Assembly: bolt the base to the flange (M6 x 12 socket heads, from the pocket side). Lay the microscope in the
// base's half-pocket, cable end towards the plate, shoulder against the lip, ZOOM button in its window; lead the
// cable out through the low side window. Put the cap on and tighten the four M3 x 20 (nuts in the hex pockets on
// the base's flanges) evenly until the body no longer turns by hand: the body is plastic, the squeeze is small.
// Do not let anything touch the focus wheel: the lip ends before it. Lock the wheel with a drop of glue once
// the focus is set: a wheel that has turned is what moved the focus last time.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "both";   // "base" - plate + lower half; "cap" - upper half; "both" - assembled, to look at; "fit_test"

plate_r     = 31.5;   // the flange's own 63 mm face
plate_t     = 12;
hole_d      = 6.5;    // M6 clearance
cb_d        = 11;     // socket-head counterbore
cb_depth    = 6;      // 6 mm of plate under each head: M6 x 12 screws reach 6 mm into the flange
pcd         = 50;
pin_d       = 6.2;    // the flange's 6 mm locating pin, with print clearance
pin_depth   = 7;      // the pin stands 6 mm proud of the flange
pin_angle   = 0;      // bolts at 45/135/225/315, the pin between two of them

bulb_d      = 34.5;   // (*) the rear bulb's diameter: confirm with the fit_test slice
barrel_d    = 32;     // the barrel and focus wheel in front of the shoulder
body_len    = 114.5;  // rear end to the cap's rim, which is the lens face for our purposes
shoulder_z  = 54;     // from the rear end to the step where the bulb narrows to the barrel
clr         = 0.15;   // radial clearance of the pocket round the bulb
gap         = 0.6;    // the halves stop this short of each other: the bolts close them onto the body
lip_clr     = 0.3;    // radial clearance of the lip round the 32 barrel (the wheel is right behind it)
lip_h       = 2;      // the lip's height: the flat ring between the shoulder and the wheel is ~2 mm
chamfer     = 1;      // the lip's lead-in, so the pocket's roof prints without support
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end: room for the cable to turn 90 deg out of the side window

flange_w    = 10;     // the bolt flanges on either side (x), past the shell
flange_t    = 7;      // each half's flange thickness (y)
bolt_d      = 3.4;    // M3 clearance
nut_d       = 6.6;    // M3 nut pocket across corners (5.7 across flats, plus print clearance)
nut_depth   = 2.8;
head_d      = 6.4;    // M3 socket-head recess
head_depth  = 3;

win_w       = 10;     // the cable window, towards -y, in the base
win_h       = 8;      // its height above the rear end

// Windows over the buttons, each [z from the rear end, angle]: 270 = -y, in the base; 90 = +y, in the cap.
// (*) SNAP's position still to be measured; keep both away from 0 and 180, where the flanges are.
buttons     = [[44, 270], [44, 90]];
button_w    = 12;
button_h    = 12;

fit_test_h  = 16;     // the fit-test slice: the top of the base's pocket, with the lip

$fn = 120;

bulb_r   = bulb_d / 2 + clr;
lip_r    = barrel_d / 2 + lip_clr;
R_out    = bulb_r + wall;
Z_rear   = plate_t + cable_gap;              // the rear end's seat
Z_shoul  = Z_rear + shoulder_z;              // the shoulder, where the lip starts
Z_top    = Z_shoul + lip_h;
bolt_zs  = [plate_t + 16, Z_top - 12];
bolt_x   = R_out + flange_w / 2 - 0.5;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("holder height above the plate: ", Z_top - plate_t, " mm; lip bore ", 2 * lip_r, ", pocket bore ", 2 * bulb_r));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
        rotate(pin_angle) translate([pcd / 2, 0, -1]) cylinder(d = pin_d, h = pin_depth + 1);
    }

// The pocket: a cylinder for the bulb, then the chamfer down to the lip.
module bore()
    rotate_extrude() polygon([
        [0, plate_t - 0.01], [bulb_r, plate_t - 0.01], [bulb_r, Z_shoul],
        [lip_r, Z_shoul + chamfer], [lip_r, Z_top + 1], [0, Z_top + 1]]);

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
else if (part == "cap") translate([0, 0, -plate_t]) cap();   // its bottom ring on the bed
else if (part == "fit_test")
    translate([0, 0, -(Z_top - fit_test_h)])
        intersection() { half(-1); translate([-100, -100, Z_top - fit_test_h]) cube([200, 200, fit_test_h + 1]); }
else { base(); cap(); }
