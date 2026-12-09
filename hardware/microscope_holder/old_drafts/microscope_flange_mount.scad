// UR5e tool-flange mount for the USB microscope, v1 - the microscope on the tool axis, lens down.
//
// Same flange plate as the endoscope mount v3 (its dimensions fit). On it stands a split-clamp tube that grips the
// microscope's body, so the lens sits ON the tool axis: a wrist turn then spins the picture about the lens
// instead of swinging the lens round a circle, and the app's lens offset becomes (0, 0).
// Print flange face down, no supports, 25 % infill with 4 perimeters (the clamp lugs and the plate under the bolt
// heads are then solid where it matters), PETG or ABS (not PLA: it creeps under the clamp). Units: mm.
//
// Before printing the whole part, set part = "fit_test" and print the 14 mm ring: it is the same bore, slit and
// clamp, and tells you in 15 minutes whether the microscope slides in snugly and the clamp grips it.
//
// Assembly: bolt the plate to the flange (M6 x 12 socket heads, from the tube side). Slide the microscope into the
// tube's open end, rear (cable) end first, with the red zoom button facing the button window, until the rear end rests
// on the three pegs; thread its cable out through the low side window. The tube holds the rear `grip_len` of the
// body; the focus wheel and the lens stand clear outside it. Tighten the two M3 x 16 clamp bolts (nuts sit in the hex
// pockets) only snug: the body is plastic, and a soft pad under the clamp is better than force.
// Do not clamp the focus wheel: the tube stops short of it. Lock the wheel with a drop of glue once the focus is
// set: a wheel that has turned is what moved the focus last time.
//
// After printing, put LENS_FROM_FLANGE (echoed below) into config/microscope.json as lens_below_flange_m,
// set lens_offset_tool_m to [0, 0], and refit flange_to_focus_m with scripts/microscope_scan.py --fit-pivot.

part = "mount";   // "mount" - the whole holder; "fit_test" - the clamp ring alone

plate_r     = 31.5;   // the flange's own 63 mm face
plate_t     = 12;
hole_d      = 6.5;    // M6 clearance
cb_d        = 11;     // socket-head counterbore
cb_depth    = 6;      // 6 mm of plate under each head: M6 x 12 screws reach 6 mm into the flange
pcd         = 50;
pin_d       = 6.2;    // the flange's 6 mm locating pin, with print clearance
pin_depth   = 7;      // the pin stands 6 mm proud of the flange
pin_angle   = 0;      // bolts at 45/135/225/315, the pin between two of them

// The microscope (measured 2026-11-26 from caliper photos; confirm the two starred numbers with the fit_test ring):
// 113 mm from the clear cap's rim to the rear end. From the lens end: clear cap 0-15 (cone, 25 at the rim, 32 at
// the base); black front barrel 15-57, 32 wide, with the knurled focus wheel at 28-55; rear grip 57-113, a bulb of
// about 34.5 (*) that is cylindrical from 57 to ~90 and tapers to the rear end; red zoom button at ~66; cable out of
// the rear end. The tube grips the bulb's cylindrical part and leaves the tapered end loose inside it.
barrel_d    = 34.5;   // (*) the rear bulb's diameter where the tube grips it
fit         = 0.3;    // slip fit: the clamp does the gripping
body_len    = 113;    // from the rear (cable) end to the cap's rim, which is the lens face for our purposes
grip_len    = 54;     // the tube holds this much of the body from its rear end: it must end below the focus wheel (57)
slit_from   = 22;     // the slit and clamp bolts start this far above the rear end: the tapered end below is not gripped
peg_h       = 10;     // the pegs lift the rear end off the plate, so the cable (out of the back) has room to bend 90 deg
wall        = 3.5;
tube_len_test = 14;   // the fit-test ring's height

slit        = 1.0;    // the clamp's slit, towards +y
lug_w       = 16;     // the clamp lugs, along x
lug_d       = 8;      // their depth past the tube wall
bolt_d      = 3.4;    // M3 clearance
nut_d       = 6.6;    // M3 nut pocket across corners (5.7 across flats, plus print clearance)
nut_depth   = 2.8;
head_d      = 6.4;    // M3 socket-head recess
head_depth  = 2.8;

win_w       = 10;     // the cable window, towards -y
win_h       = 12;     // its height above the pegs

// Windows over the two buttons (ZOOM and SNAP), so the tube does not hold them pressed. Each is [z, angle]:
// z from the rear end to the button's centre, angle round the axis (0 = +x, 90 = +y where the clamp slit is,
// 270 = -y where the cable window is). Keep buttons away from 90: a window there would cut the clamp lugs.
// Turn the microscope in the tube so that neither button faces the lugs.
// (*) SNAP's position still to be measured: set it here before printing.
buttons     = [[47, 270], [47, 0]];
button_w    = 12;
button_h    = 12;

focus_window = false; // cut a finger window towards +x at the focus wheel (only needed if grip_len reaches past it)
focus_z      = 70;    // from the rear end to the focus wheel's centre (wheel spans 58-85)
focus_w      = 28;
focus_h      = 16;

$fn = 96;

bore_d   = barrel_d + fit;
tube_r   = bore_d / 2 + wall;
tube_z0  = plate_t;
tube_top = plate_t + peg_h + grip_len;
LENS_FROM_FLANGE = plate_t + peg_h + body_len;
assert(grip_len < focus_z - focus_w / 2 || focus_window, "the tube reaches the focus ring: shorten grip_len or set focus_window = true");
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
    for (a = [30, 90, 150]) rotate(a) translate([bore_d / 2 - 5, 0, plate_t - 0.01])
        cylinder(d = 5, h = peg_h + 0.01);

module clamp_bolt() {
    rotate([0, 90, 0]) cylinder(d = bolt_d, h = lug_w + 2, center = true);
    translate([-lug_w / 2 - 0.01, 0, 0]) rotate([0, 90, 0]) cylinder(d = nut_d, h = nut_depth, $fn = 6);
    translate([lug_w / 2 - head_depth + 0.01, 0, 0]) rotate([0, 90, 0]) cylinder(d = head_d, h = head_depth + 1);
}

module clamp_tube(z0, z1, slit_z0)
    difference() {
        union() {
            translate([0, 0, z0]) cylinder(r = tube_r, h = z1 - z0);
            translate([-lug_w / 2, tube_r - 3, z0]) cube([lug_w, lug_d + 3, z1 - z0]);
        }
        translate([0, 0, z0 - 0.01]) cylinder(d = bore_d, h = z1 - z0 + 0.02);
        translate([-slit / 2, 0, slit_z0]) cube([slit, tube_r + lug_d + 1, z1 - slit_z0 + 0.01]);
        for (f = [0.25, 0.75]) translate([0, tube_r + lug_d / 2, slit_z0 + (z1 - slit_z0) * f]) clamp_bolt();
    }

module mount() {
    plate();
    pegs();
    difference() {
        clamp_tube(tube_z0, tube_top, tube_z0 + peg_h + slit_from);
        translate([-win_w / 2, -(tube_r + 1), tube_z0]) cube([win_w, tube_r + 1, peg_h + win_h]);
        for (b = buttons) rotate(b[1] - 270)
            translate([-button_w / 2, -(tube_r + lug_d + 1), tube_z0 + peg_h + b[0] - button_h / 2]) cube([button_w, tube_r + lug_d + 1, button_h]);
        if (focus_window)
            translate([0, -focus_w / 2, tube_z0 + peg_h + focus_z - focus_h / 2]) cube([tube_r + 1, focus_w, focus_h]);
    }
}

if (part == "fit_test") clamp_tube(0, tube_len_test, 0);
else mount();
