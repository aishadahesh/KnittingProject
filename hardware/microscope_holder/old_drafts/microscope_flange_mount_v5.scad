// UR5e tool-flange mount for the USB microscope, v5 - ONE PIECE push-fit through the plate, like the endoscope
// mount v3: no bolts on the holder, the bore starts wide and ends exactly the barrel's width. Lens down, on axis.
//
// The microscope is wide at the back (the 34.5 bulb) and narrow at the front (the 32 barrel and the 32.5 focus
// wheel), so the narrow end cannot be pressed into a tube from its mouth: the bulb would never pass. Instead the
// plate has a hole in the middle and the microscope goes in LENS-FIRST from the flange side, before the plate is
// bolted to the robot: cap, barrel and wheel pass through, the bulb follows into its loose chamber, its shoulder
// lands on the step, and the barrel is pushed into the tapered end until it is tight, held by friction with the
// plastic (a drop of glue if ever loose). Bolting the plate to the flange then closes the hole.
// From the flange down: the plate's hole (35.5), a loose chamber for the bulb (nothing presses the buttons), the
// step, a loose chamber for the focus wheel (it must turn free), and the press band: a cone from barrel + 0.6 down
// to barrel + press at the mouth, 20 long on the hard black barrel.
// The cable leaves the rear end, turns inside the plate's hole and runs out through a channel in the plate's
// flange face, between two of the M6s; the robot's flange closes that channel.
//
// The plate is the endoscope plate (63 face, 12 thick, 4 x M6 counterbored on the 50 circle, the 6 pin) with the
// hole added: the ring between the hole and the counterbores is thin (~1.8) in the top 6 mm, but the 6 mm under the
// bolt heads keeps ~3.7 and the sleeve ties it all together.
// Print standing on the flange face, no supports, 25 % infill with 4 perimeters, PETG or ABS. Units: mm.
//
// Before printing all of it, set part = "fit_test": the last 25 mm, with the step and the press band. Push the
// barrel in from the wide side: it should need firm thumb pressure for the last few mm and then not fall out, the
// wheel should turn free, the shoulder should land on the step. Too tight to push: press = 0.1. Loose: press = -0.1.
//
// The microscope (measured 2026-11-26 from caliper photos): 114.5 from the clear cap's rim to the rear end. From
// the rear end: bulb 0-54, 34.5 wide, tapering towards the cable end; a step down to 32 at 54; knurled focus wheel
// 54-79; fixed black barrel 79-99, 32 wide; clear cap 99-114.5 (cone, 32 at its base, 25 at the rim); buttons on
// the bulb; cable straight out of the rear end.
//
// Assembly: with the holder off the robot, feed the microscope lens-first through the plate's hole and push until
// the barrel is tight in the press band and the shoulder is on the step. Lay the cable into the channel in the
// flange face. Bolt the plate to the flange (M6 x 12 socket heads). To take the microscope out, unbolt the plate
// and push it back out from the lens end. Lock the focus wheel with a drop of glue once the focus is set.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "mount";   // "mount", or "fit_test": the last 25 mm with the step and the press band

plate_r     = 31.5;
plate_t     = 12;
hole_d      = 6.5;
cb_d        = 11;
cb_depth    = 6;
pcd         = 50;
pin_d       = 6.2;
pin_depth   = 7;
pin_angle   = 0;

barrel_d    = 32;     // (*) the fixed barrel between the wheel and the cap: the pressed part
bulb_d      = 34.5;   // the rear bulb
wheel_d     = 32.5;   // (*) the focus wheel; its chamber must not touch it
body_len    = 114.5;  // rear end to the cap's rim, which is the lens face for our purposes
shoulder_z  = 54;     // from the rear end to the step down from the bulb
wheel_end_z = 79;     // from the rear end to where the wheel ends and the barrel starts
cap_z       = 99;     // from the rear end to the cap's base: the sleeve ends here
press       = 0.0;    // bore at the mouth = barrel_d + press
entry_extra = 0.6;    // how much wider the press band is where the barrel enters it (at the wheel chamber)
wheel_clr   = 0.6;    // radial clearance round the wheel
bulb_clr    = 0.5;    // radial clearance round the bulb, and of the plate's hole
chamfer     = 1;      // lead-in at the step, so its roof prints without support
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end: with the plate's hole, 22 mm for the cable to turn in

chan_w      = 10;     // the cable channel in the flange face, towards -y (between the M6s at 225 and 315)
chan_h      = 8;
fit_test_h  = 25;

$fn = 120;

bulb_r   = bulb_d / 2 + bulb_clr;
wheel_r  = wheel_d / 2 + wheel_clr;
R_out    = bulb_r + wall;
Z_rear   = plate_t + cable_gap;
Z_shoul  = Z_rear + shoulder_z;
Z_grip   = Z_rear + wheel_end_z;
Z_top    = Z_rear + cap_z;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("holder height above the plate: ", Z_top - plate_t, " mm; plate hole ", 2 * bulb_r, "; press band ",
         barrel_d + entry_extra, " -> ", barrel_d + press));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
        rotate(pin_angle) translate([pcd / 2, 0, -1]) cylinder(d = pin_d, h = pin_depth + 1);
        translate([0, 0, -1]) cylinder(r = bulb_r, h = plate_t + 2);                       // the way in
        translate([-chan_w / 2, -(plate_r + 1), -1]) cube([chan_w, plate_r + 1, chan_h + 1]);  // the cable channel
    }

module bore()
    rotate_extrude() polygon([
        [0, plate_t - 0.01], [bulb_r, plate_t - 0.01], [bulb_r, Z_shoul], [wheel_r, Z_shoul + chamfer],
        [wheel_r, Z_grip], [(barrel_d + entry_extra) / 2, Z_grip + chamfer], [(barrel_d + press) / 2, Z_top],
        [(barrel_d + press) / 2, Z_top + 1], [0, Z_top + 1]]);

module sleeve()
    difference() {
        translate([0, 0, plate_t - 0.01]) cylinder(r = R_out, h = Z_top - plate_t + 0.01);
        bore();
    }

if (part == "fit_test")
    translate([0, 0, -(Z_top - fit_test_h)])
        intersection() { sleeve(); translate([-100, -100, Z_top - fit_test_h]) cube([200, 200, fit_test_h + 1]); }
else { plate(); sleeve(); }
