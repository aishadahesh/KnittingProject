// UR5e tool-flange mount for the USB microscope, option C - a plain push-fit tube, like the endoscope mount v3.
// Microscope on the tool axis, lens down. No bolts, no clamp: the bore is a slight cone, a little wider at the
// mouth so the rear bulb threads in easily, and exactly the bulb's width deeper down, so the body is pushed in
// with force and held by friction with the plastic (a drop of glue if it is still loose).
// Same flange plate as the endoscope mounts. Print flange face down, no supports, 25 % infill, 4 perimeters,
// PETG or ABS. Units: mm.
//
// The catch, compared with v2: the bulb is hollow plastic and not a true cylinder, so only a narrow band of it is
// tight, and the tube cannot be opened again without pulling the microscope out against that friction.
//
// Assembly: bolt the plate to the flange (M6 x 12, from the tube side). Thread the microscope into the tube's mouth,
// cable end first, ZOOM button towards its window, and push until the rear end meets the pegs; lead the cable out
// through the low side window. The focus wheel stays just outside the mouth.

part = "mount";   // "mount", or "fit_test": the lowest 20 mm of the tube's tight band, to try the press fit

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
body_len    = 114.5;
shoulder_z  = 54;     // from the rear end to the step down to the barrel; the tube ends 1 mm short of it
taper_z     = 24;     // from the rear end to where the bulb reaches its full width: the tight band starts here
press       = 0.0;    // bore at the tight band = bulb_d + press. If it will not go in, use 0.1; if loose, -0.1
mouth_extra = 1.2;    // how much wider the bore is at the mouth
wall        = 3.5;
cable_gap   = 10;
skirt_h     = 5;
skirt_r_add = 4;

win_w       = 10;     // the cable window, towards -y
win_h       = 8;
buttons     = [[44, 270], [44, 90]];   // [z from the rear end, angle]; (*) SNAP still to be measured
button_w    = 12;
button_h    = 12;

$fn = 120;

Z_rear   = plate_t + cable_gap;
Z_tight  = Z_rear + taper_z;
Z_top    = Z_rear + shoulder_z - 1;
tube_r   = (bulb_d + mouth_extra) / 2 + wall;
LENS_FROM_FLANGE = Z_rear + body_len;
echo(str("lens face is ", LENS_FROM_FLANGE, " mm below the flange face: lens_below_flange_m = ", LENS_FROM_FLANGE / 1000));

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

module bore()
    union() {
        translate([0, 0, plate_t]) cylinder(d = bulb_d + press, h = Z_tight - plate_t + 0.01);
        translate([0, 0, Z_tight]) cylinder(d1 = bulb_d + press, d2 = bulb_d + mouth_extra, h = Z_top - Z_tight + 1);
    }

module window(z, ang, w, h)
    rotate(ang - 270) translate([-w / 2, -(tube_r + 2), Z_rear + z - h / 2]) cube([w, tube_r + 2, h]);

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
