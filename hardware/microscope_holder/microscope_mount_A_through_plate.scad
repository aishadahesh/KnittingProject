// UR5e tool-flange mount for the USB microscope, design A - ONE PIECE, no bolts: the microscope goes in through
// the plate, and the sleeve is wide at the plate and small at its far end, so the wide part of the microscope can
// never pass out of it. Microscope on the tool axis, lens down, the clear cap REMOVED.
//
// The microscope is wide at the back (the 34.5 bulb) and narrow in front (the 32.5 focus wheel and the 32 barrel).
// The plate has a hole in the middle, 1 mm wider than the bulb; the sleeve behind it is the bulb's size, and ends,
// just past the step where the bulb narrows, with a lip only 33.5 wide. With the holder off the robot, the
// microscope is pushed in through the plate's hole, lens first: wheel and barrel pass through the lip, the bulb
// follows into the sleeve, and its shoulder lands on the lip. Bolting the plate to the robot then closes the
// hole behind it. The body cannot move towards the lens (the shoulder is on the lip) nor towards the flange (the
// flange is there), and a 10 mm band of the sleeve is exactly the bulb's width, a light press like the camera
// mount's, so it does not rattle or turn. The wheel and the barrel stand free below the lip.
// The cable leaves the rear end, turns in the room between the rear end and the flange, and goes out through a
// window at the back of the sleeve. Windows for the two buttons on the bulb, so nothing holds them pressed.
//
// The plate is the one of the printed camera mount (endoscope_flange_mount_v4.stl, measured 2026-11-30): 63 face,
// 4 thick, 4 x M6 clearance 6.5 on the 50 circle with 10.5 x 2 counterbores, no pin hole; the same M6 screws as
// the camera mount, their heads standing 4 mm proud of the plate, so the sleeve's foot has four notches for them.
// With the 35.5 hole added, the ring between the hole and the counterbores is 2 mm in the top 2 mm of the plate
// and 4 mm under the heads; the sleeve ties the plate together.
// Print standing on the flange face, no supports, 25 % infill with 4 perimeters, PETG or ABS. Units: mm.
//
// Before printing all of it, set part = "fit_test": the far 25 mm of the sleeve, with the press band and the lip.
// Push the microscope in lens first from the wide side: wheel and barrel should pass the lip, the bulb should
// need firm hand pressure through the band and then sit with its shoulder on the lip.
// Too tight: press = 0.1. Loose: press = -0.1. Wheel does not pass the lip: raise lip_d.
//
// The microscope (measured 2026-11-26 from caliper photos), with the clear cap removed, from the rear end:
// bulb 0-54, 34.5 wide, cylindrical from ~24 to 54 and tapering towards the cable end; a step down to 32 at 54;
// knurled focus wheel 54-78 (*) and the 40X-1000X ring to 81; the narrow fixed barrel 81-95, 29 wide (caliper,
// 2026-11-29), the lens in its front face; the wheel's own width is still (*) and the lip is sized to it; ZOOM button on the
// bulb at ~44; SNAP button position (*) still to be measured; cable straight out of the rear end.
//
// Assembly: with the holder off the robot, feed the microscope lens first through the plate's hole, buttons
// towards their windows, and push until the shoulder is on the lip. Lead the cable out through the back window.
// Bolt the plate to the flange with the camera mount's four M6 socket heads. To take the microscope out, unbolt the plate and push the
// microscope back out from the lens end. Set the focus (the wheel is free), then lock it with a drop of glue.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "mount";   // "mount", or "fit_test": the far 25 mm, with the press band and the lip

plate_r     = 31.5;   // the plate of the printed camera mount, endoscope_flange_mount_v4.stl
plate_t     = 4;
hole_d      = 6.5;
cb_d        = 10.5;
cb_depth    = 2;
pcd         = 50;
head_clear_d = 11;    // room for the M6 heads, which stand 4 mm proud of the plate, where they meet the sleeve's foot
head_clear_h = 5;

bulb_d      = 34.5;   // (*) the rear bulb's diameter: confirm with the fit_test
wheel_d     = 32.5;   // (*) the focus wheel: it must pass the lip
body_len    = 95;     // rear end to the front of the barrel, the clear cap removed (caliper, 2026-11-29: "about 9.5 cm")
shoulder_z  = 54;     // from the rear end to the step where the bulb narrows to the wheel
entry_clr   = 0.5;    // radial clearance of the plate's hole and of the loose part of the sleeve round the bulb
sleeve_clr  = 0.15;   // radial clearance of the sleeve round the bulb's full-width part (24-54)
press       = 0.0;    // the press band is bulb_d + press ...
press_z     = 40;     // ... from this far from the rear end ...
press_len   = 10;     // ... for this long
lip_d       = wheel_d + 1;   // the lip's bore: the wheel must pass it, the bulb must not
lip_h       = 2;      // the lip's height past the step
chamfer     = 1;      // lead-ins, so the narrowings print without support
hole_chamfer = 1.5;   // lead-in on the flange-face edge of the plate's hole
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end; with the hole, 22 mm from the flange face for the cable to turn

slot_w      = 5;      // the cable slot through the plate at the back, like the camera mount's: the cable is laid in sideways
win_w       = 8;      // the window continuing up the sleeve's wall from the slot
win_h       = 18;
buttons     = [[44, 270], [44, 90]];   // [z from the rear end, angle]; (*) SNAP still to be measured
button_w    = 12;
button_h    = 12;
fit_test_h  = 25;

$fn = 120;

entry_r  = bulb_d / 2 + entry_clr;
sleeve_r = bulb_d / 2 + sleeve_clr;
press_r  = (bulb_d + press) / 2;
lip_r    = lip_d / 2;
R_out    = entry_r + wall;
Z_rear   = plate_t + cable_gap;
Z_full   = Z_rear + 24;                 // the bulb is at full width from here
Z_press  = Z_rear + press_z;
Z_shoul  = Z_rear + shoulder_z;
Z_top    = Z_shoul + lip_h;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("plate hole ", 2 * entry_r, "; sleeve ", 2 * sleeve_r, "; press band ", 2 * press_r, " at ", press_z, "-", press_z + press_len,
         " from the rear end; lip ", lip_d, " under a ", bulb_d, " shoulder"));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
    }

// Room for the four M6 heads above the plate (they stand 4 mm proud of it), cut from the sleeve's foot where it stands over them.
module head_room()
    for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, plate_t - 0.01])
        cylinder(d = head_clear_d, h = head_clear_h + 0.01);

// The way in and the sleeve, from the flange face up: the chamfered hole, loose round the tapered rear end, the
// sleeve round the bulb, the press band, the sleeve again, the step down to the lip.
module bore()
    rotate_extrude() polygon([
        [0, -1], [entry_r + hole_chamfer + 1, -1], [entry_r, hole_chamfer], [entry_r, Z_full - chamfer],
        [sleeve_r, Z_full], [sleeve_r, Z_press - chamfer], [press_r, Z_press], [press_r, Z_press + press_len],
        [sleeve_r, Z_press + press_len + 0.5], [sleeve_r, Z_shoul], [lip_r, Z_shoul + chamfer],
        [lip_r, Z_top + 1], [0, Z_top + 1]]);

module window(z, ang, w, h)
    rotate(ang - 270) translate([-w / 2, -(R_out + 2), Z_rear + z - h / 2]) cube([w, R_out + 2, h]);

module sleeve()
    difference() {
        translate([0, 0, plate_t - 0.01]) cylinder(r = R_out, h = Z_top - plate_t + 0.01);
        translate([-win_w / 2, -(R_out + 2), plate_t - 1]) cube([win_w, R_out + 2, win_h + 1]);
        for (b = buttons) window(b[0], b[1], button_w, button_h);
    }

module mount() difference() { union() { plate(); sleeve(); } bore(); head_room();
    translate([-slot_w / 2, -(plate_r + 1), -1]) cube([slot_w, plate_r + 1, plate_t + 2]); }   // the cable slot

if (part == "fit_test")
    translate([0, 0, -(Z_top - fit_test_h)])
        intersection() { mount(); translate([-100, -100, Z_top - fit_test_h]) cube([200, 200, fit_test_h + 1]); }
else mount();
