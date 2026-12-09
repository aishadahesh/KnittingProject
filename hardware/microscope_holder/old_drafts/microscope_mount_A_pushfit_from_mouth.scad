// UR5e tool-flange mount for the USB microscope, design A - one-piece push-fit tube, like the endoscope mount v3.
// No bolts. Microscope on the tool axis, lens down, the clear cap REMOVED.
//
// The tube stands on the flange plate and ends at the step where the bulb narrows to the focus wheel: it holds
// the bulb only; the wheel and the barrel stand free below it. The microscope goes in through the open end,
// cable end first, exactly as the camera did. The bore starts wide and gets smaller: a funnel at the mouth
// (bulb + 4.5), so the bulb finds its way in by itself; then a short clear sleeve (bulb + 1); then a cone that
// closes to the bulb's width; then a tight band exactly the bulb's width, up near the plate, so the last push
// needs force and the bulb is held by friction with the plastic (a drop of glue if it is ever loose). The rear end
// lands on three pegs, with room under it for the cable to turn out of the back window.
// Windows: one at each button on the bulb, so the tube does not hold them pressed; the cable window at the back.
//
// Same flange plate as the endoscope mounts (63 face, 12 thick, 4 x M6 counterbored on the 50 circle, the pin).
// Print flange face down, no supports, 25 % infill with 4 perimeters, PETG or ABS. Units: mm.
//
// Before printing all of it, set part = "fit_test": 20 mm of the tube from the tight band up, pushed on from the
// cone side. The bulb should take firm hand pressure for the last 10 mm and then not fall out.
// Too tight: press = 0.1. Loose: press = -0.1.
//
// The microscope (measured 2026-11-26 from caliper photos), with the clear cap removed, from the rear end:
// bulb 0-54, 34.5 wide, cylindrical from ~24 to 54 and tapering towards the cable end; a step down to 32 at 54;
// knurled focus wheel 54-79; fixed black barrel 79-99, 32 wide, the lens in its front face; ZOOM button on the
// bulb at ~44; SNAP button position (*) still to be measured; cable straight out of the rear end.
//
// Assembly: bolt the plate to the flange (M6 x 12, from the tube side). Push the microscope into the mouth, cable
// end first, buttons towards their windows, until the rear end meets the pegs; lead the cable out through the
// back window. The wheel is free below the mouth: set the focus, then lock the wheel with a drop of glue.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "mount";   // "mount", or "fit_test": 20 mm of the tube from the tight band up

plate_r     = 31.5;
plate_t     = 12;
hole_d      = 6.5;
cb_d        = 11;
cb_depth    = 6;
pcd         = 50;
pin_d       = 6.2;
pin_depth   = 7;
pin_angle   = 0;

bulb_d      = 34.5;   // (*) the rear bulb's diameter: confirm with the fit_test
body_len    = 99;     // rear end to the front of the barrel, the clear cap removed (*) add any nose that stands proud
taper_z     = 24;     // from the rear end to where the bulb reaches its full width: the tight band starts here
tight_len   = 10;     // the tight band's length
cone_len    = 10;     // the cone from the tight band out to the clear sleeve
press       = 0.0;    // bore at the tight band = bulb_d + press
clear_extra = 1.0;    // the clear sleeve is bulb_d + clear_extra: the bulb slides through, the wheel is untouched
mouth_extra = 4.5;    // the funnel opens to bulb_d + mouth_extra at the mouth
funnel_h    = 8;      // the funnel's height
shoulder_z  = 54;     // from the rear end to the step where the bulb narrows to the wheel
tube_end_z  = shoulder_z - 1;   // the tube's mouth: 1 mm short of the step, so the wheel is never touched
wall        = 3.5;
cable_gap   = 10;     // plate top to the rear end: room for the cable to turn 90 deg out of the back window
skirt_h     = 5;
skirt_r_add = 4;

win_w       = 10;     // the cable window, towards -y
win_h       = 8;
buttons     = [[44, 270], [44, 90]];   // [z from the rear end, angle]; (*) SNAP still to be measured
button_w    = 12;
button_h    = 12;

$fn = 120;

Z_rear   = plate_t + cable_gap;
Z_tight  = Z_rear + taper_z;            // the tight band: Z_tight .. Z_cone
Z_cone   = Z_tight + tight_len;         // the cone: Z_cone .. Z_clear
Z_clear  = Z_cone + cone_len;           // the clear sleeve: Z_clear .. Z_funnel
Z_top    = Z_rear + tube_end_z;
Z_funnel = Z_top - funnel_h;            // the funnel: Z_funnel .. Z_top
tube_r   = (bulb_d + mouth_extra) / 2 + wall;
assert(Z_funnel > Z_clear, "the funnel reaches the cone: shorten funnel_h, cone_len or tight_len");
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));
echo(str("bore: mouth ", bulb_d + mouth_extra, " -> sleeve ", bulb_d + clear_extra, " -> tight band ", bulb_d + press,
         " at ", Z_tight - Z_rear, "-", Z_cone - Z_rear, " from the rear end"));

module plate()
    difference() {
        cylinder(r = plate_r, h = plate_t);
        for (a = [45 : 90 : 315]) rotate(a) translate([pcd / 2, 0, 0]) {
            translate([0, 0, -1]) cylinder(d = hole_d, h = plate_t + 2);
            translate([0, 0, plate_t - cb_depth]) cylinder(d = cb_d, h = cb_depth + 1);
        }
        rotate(pin_angle) translate([pcd / 2, 0, -1]) cylinder(d = pin_d, h = pin_depth + 1);
    }

module pegs()
    for (a = [30, 90, 150]) rotate(a) translate([bulb_d / 2 - 5, 0, plate_t - 0.01]) cylinder(d = 5, h = cable_gap + 0.01);

// From the plate up: loose round the tapered rear end, the tight band, the cone, the clear sleeve, the funnel.
module bore()
    rotate_extrude() polygon([
        [0, plate_t - 0.01], [(bulb_d + press) / 2, plate_t - 0.01], [(bulb_d + press) / 2, Z_cone],
        [(bulb_d + clear_extra) / 2, Z_clear], [(bulb_d + clear_extra) / 2, Z_funnel],
        [(bulb_d + mouth_extra) / 2, Z_top], [(bulb_d + mouth_extra) / 2, Z_top + 1], [0, Z_top + 1]]);

module window(z, ang, w, h)
    rotate(ang - 270) translate([-w / 2, -(tube_r + skirt_r_add + 2), Z_rear + z - h / 2]) cube([w, tube_r + skirt_r_add + 2, h]);

module tube()
    difference() {
        union() {
            translate([0, 0, plate_t - 0.01]) cylinder(r = tube_r, h = Z_top - plate_t + 0.01);
            translate([0, 0, plate_t - 0.01]) cylinder(r1 = tube_r + skirt_r_add, r2 = tube_r, h = skirt_h);
        }
        bore();
        translate([-win_w / 2, -(tube_r + skirt_r_add + 1), plate_t]) cube([win_w, tube_r + skirt_r_add + 1, cable_gap + win_h]);
        for (b = buttons) window(b[0], b[1], button_w, button_h);
    }

if (part == "fit_test")
    translate([0, 0, -Z_tight]) intersection() { tube(); translate([-100, -100, Z_tight]) cube([200, 200, 20]); }
else { plate(); pegs(); tube(); }
