// UR5e tool-flange mount for the USB microscope, design B - open frame to a snap clip on the narrow barrel.
// One piece. Microscope on the tool axis, lens down, the clear cap REMOVED.
//
// Nothing encloses the bulb: two posts run from the flange plate down past it, on either side, to a C-shaped clip
// round the fixed black barrel between the focus wheel and the lens end (32 wide, 20 long, hard, nothing on it to
// press). The clip's mouth is 1.5 narrower than the barrel, so the microscope is laid into the frame from the
// open side and the barrel pressed into the clip until the arms snap round it; one M3 across the lugs at the
// mouth then closes it tight. Above the clip a half-ring cradles the focus wheel without touching it; its top
// edge sits under the bulb's shoulder, so even with the bolt loose the body cannot slide towards the lens.
//
// Same flange plate as the endoscope mounts. Print standing on the flange face, no supports, 25 % infill with
// 4 perimeters, PETG (it springs; PLA is brittle for the snap). Units: mm.
//
// Before printing all of it, set part = "fit_test": the cradle and the clip. Press the barrel into the clip: it
// should snap in with firm thumb pressure and not fall out, the wheel should turn free in the cradle, and the
// bulb's shoulder should land on the cradle's edge. Snap too hard: raise `mouth`; too soft: lower it.
//
// The microscope (measured 2026-11-26 from caliper photos), with the clear cap removed, from the rear end:
// bulb 0-54, 34.5 wide; a step down to 32 at 54; knurled focus wheel 54-79; fixed black barrel 79-99, 32 wide,
// the lens in its front face; the ZOOM and SNAP buttons on the bulb; cable straight out of the rear end.
//
// Assembly: bolt the plate to the flange (M6 x 12 socket heads, from the frame side). Lay the microscope into the
// frame from the open side, cable end towards the plate, buttons facing the open side, and press the barrel
// into the clip until it snaps. Fit the M3 x 30 across the lugs (nut in the hex pocket) and tighten until the
// body no longer turns by hand. The cable leaves the rear end and bends out between the posts. Lock the focus
// wheel with a drop of glue once the focus is set: a wheel that has turned is what moved the focus last time.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "mount";   // "mount", or "fit_test": the cradle and the clip alone

plate_r     = 31.5;
plate_t     = 12;
hole_d      = 6.5;
cb_d        = 11;
cb_depth    = 6;
pcd         = 50;
pin_d       = 6.2;
pin_depth   = 7;
pin_angle   = 0;

barrel_d    = 32;     // (*) the fixed barrel between the wheel and the lens end: the gripped part
bulb_d      = 34.5;   // the rear bulb
wheel_d     = 32.5;   // (*) the focus wheel; the cradle must not touch it
body_len    = 99;     // rear end to the front of the barrel, the clear cap removed (*) add any nose that stands proud
shoulder_z  = 54;     // from the rear end to the step down from the bulb
wheel_end_z = 79;     // from the rear end to where the wheel ends and the barrel starts
clip_len    = 20;     // the clip, from the wheel down: 20 = the barrel up to where the cap screwed on (*)
grip_clr    = 0.1;    // radial clearance of the clip's bore round the barrel
mouth       = 30.5;   // the clip's opening: 1.5 less than the barrel = 0.75 of spring per arm. 32.5 = no snap
wheel_clr   = 0.6;    // radial clearance of the cradle round the wheel
bulb_clr    = 0.75;   // radial clearance of the posts round the bulb
chamfer     = 1;      // lead-ins at the steps, so they print without support
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end
post_angle  = 50;     // each post's width round the axis, degrees, centred on +x and -x

lug_t       = 6;
lug_len     = 12;
bolt_d      = 3.4;
nut_d       = 6.6;
nut_depth   = 2.8;
head_d      = 6.4;
head_depth  = 3;

$fn = 120;

grip_r   = barrel_d / 2 + grip_clr;
wheel_r  = wheel_d / 2 + wheel_clr;
bulb_r   = bulb_d / 2 + bulb_clr;
R_out    = bulb_r + wall;          // the posts' and the cradle's outside
R_clip   = grip_r + wall;          // the clip's outside: thinner arms spring better
Z_rear   = plate_t + cable_gap;
Z_shoul  = Z_rear + shoulder_z;
Z_grip   = Z_rear + wheel_end_z;
Z_top    = Z_grip + clip_len;
lug_y0   = sqrt(grip_r * grip_r - (mouth / 2) * (mouth / 2)) + 0.5;
bolt_z   = (Z_grip + chamfer + Z_top) / 2;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("clip bore ", 2 * grip_r, ", mouth ", mouth, "; cradle bore ", 2 * wheel_r, " under a ", bulb_d, " shoulder"));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
        rotate(pin_angle) translate([pcd / 2, 0, -1]) cylinder(d = pin_d, h = pin_depth + 1);
    }

// Two posts, arcs of the bulb's circle, from the plate down to the top of the clip.
module posts()
    for (s = [0, 180]) rotate(s - post_angle / 2)
        rotate_extrude(angle = post_angle)
            polygon([[bulb_r, plate_t - 0.01], [R_out, plate_t - 0.01], [R_out, Z_grip + chamfer], [bulb_r, Z_grip + chamfer]]);

// The cradle: a half-ring on the closed side round the wheel, chamfered where the bulb's shoulder sits on it.
module cradle()
    rotate(180) rotate_extrude(angle = 180)
        polygon([[bulb_r, Z_shoul], [R_out, Z_shoul], [R_out, Z_grip + chamfer], [wheel_r, Z_grip + chamfer],
                 [wheel_r, Z_shoul + chamfer]]);

module lugs()
    for (s = [-1, 1]) translate([s > 0 ? mouth / 2 : -(mouth / 2 + lug_t), lug_y0, Z_grip + chamfer])
        cube([lug_t, lug_len, Z_top - Z_grip - chamfer]);

module lug_bolt() translate([0, lug_y0 + lug_len / 2, bolt_z]) {
    rotate([0, 90, 0]) cylinder(d = bolt_d, h = mouth + 2 * lug_t + 2, center = true);
    translate([-(mouth / 2 + lug_t) - 1, 0, 0]) rotate([0, 90, 0]) cylinder(d = nut_d, h = nut_depth + 1, $fn = 6);
    translate([mouth / 2 + lug_t - head_depth, 0, 0]) rotate([0, 90, 0]) cylinder(d = head_d, h = head_depth + 1);
}

// The clip: a ring round the barrel, its mouth cut open towards +y, a chamfer where the wheel's cradle meets it.
module clip()
    difference() {
        union() {
            translate([0, 0, Z_grip]) cylinder(r = R_clip, h = Z_top - Z_grip);
            lugs();
        }
        rotate_extrude() polygon([[0, Z_grip - 1], [wheel_r, Z_grip - 1], [wheel_r, Z_grip], [grip_r, Z_grip + chamfer],
                                  [grip_r, Z_top + 1], [0, Z_top + 1]]);
        translate([-mouth / 2, 0, Z_grip - 1]) cube([mouth, R_clip + lug_len + 2, Z_top - Z_grip + 2]);
        lug_bolt();
    }

module frame() { posts(); cradle(); clip(); }

if (part == "fit_test") translate([0, 0, -Z_shoul]) { cradle(); clip(); }
else { plate(); frame(); }
