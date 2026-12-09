# STL builder

The `.scad` files one level up are the design; these scripts rebuild the STLs from the same numbers without
OpenSCAD (a small Python CSG kernel, numpy only). If you change a number in a `.scad`, change it in
`build_mounts.py` too, or simply export the STL from OpenSCAD instead.

    python build_mounts.py out      # builds the raw STLs into out/
    python fix_mesh.py out/X.stl X.stl   # welds and closes the mesh (removes T-junctions) for the slicer
    python render_stl.py X.stl X.png     # four-view preview
