HD pack v2 build scripts (Real-ESRGAN animevideov3 x4 + adaptive blend for sharp geometry + auto filter).
Pipeline: upscale originals -> hd_filter.py (metrics) -> build_final_pack.py -> shrink_pack.py <src> <out> 256 (4x only if native <= 64 px).
Texture names for sources without a capture: run dl-play with DL_HD_KEYS=<dir of .idx files> (mk_idx.py makes them).
Needs the authored-mip fix in hd_textures.rs.
