# External data ledger

Record a dataset here before it enters a training run. This file is the
provenance record for Svyable's GEMS work. It is not the applicant's official
rules certification, and it is not an organizer pre-approval.

Access check for the rows added below: **2026-12-01**.

Competition position, from the DOE/NLR rules as summarized in
[PRIZE_ELIGIBILITY_COMMERCIALIZATION_PREFLIGHT_2026-10-28.md](PRIZE_ELIGIBILITY_COMMERCIALIZATION_PREFLIGHT_2026-10-28.md)
(§§3.2, 3.5, A.4–A.5) and [STRATEGY.md](STRATEGY.md): external data may be used
when the team has the rights to it and can give the organizers what they need
to reproduce and verify the entry. Public-domain U.S. Government work and
CC BY 4.0 data meet that rights test. They are **feature priors**. They are
not a substitute for the hidden test labels, and they are not uploaded as the
prediction raster.

Nothing in this ledger is committed as a tile, GeoJSON cache, checkpoint, or
submission GeoTIFF. Caches belong under `data/external/` (gitignored) or
outside the repository.

## Cleared feature sources

### USGS 3DEP 1/3 arc-second DEM (~10 m)

| Field | Record |
|---|---|
| Product | USGS 3D Elevation Program (3DEP) 1/3 arc-second seamless DEM, about 10 m posting |
| Publisher | U.S. Geological Survey |
| Source URL | https://www.usgs.gov/3d-elevation-program |
| Download | The National Map Downloader, https://apps.nationalmap.gov/downloader/ |
| License | Public domain. USGS-authored or produced data are U.S. Government work, 17 USC §105. Policy: https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits |
| Attribution | U.S. Geological Survey, 3D Elevation Program |
| Redistribution | The seamless 1/3 arc-second DEM is a USGS product and may be copied with the usual USGS credit. Do not commit tiles to this repo. |
| GEMS use | Allowed as an external terrain feature (slope, curvature, relief) resampled onto the EPSG:32611 100 m grid, with the transform and nodata recorded. Not a label source. |
| This change | License recorded so a later 3DEP channel is not blocked on rights. No DEM tiles are downloaded here, and no featurizer is added. |
| Local path | `data/external/usgs-3dep/` when a later run downloads tiles |

The competition's `data/raw/tnm_items.json` link list is a separate, still
unverified pointer at individual TNM URLs. Use the public-domain 3DEP product
above; do not assume every linked partner lidar tile carries the same terms
until that tile is checked.

### Macrostrat geologic map lines (`type` contains `fault`)

| Field | Record |
|---|---|
| Product | Macrostrat integrated geologic-map lines, fault types only |
| Publisher | Macrostrat, University of Wisconsin-Madison (Peters, S.E. et al.) |
| API root | https://macrostrat.org/api/v2 (license field `CC-BY 4.0`; `/api/v2/meta` reported version **2.6.0** on 2026-12-01) |
| Citation they request | Peters, S.E. et al. Macrostrat: a platform for geological data integration and deep-time research. https://macrostrat.org, accessed 2026-12-01 |
| Tile terms | https://tiles.macrostrat.org/ — carto tiles are CC BY 4.0 International. Cite Macrostrat and the original provider for each `source_id` (https://macrostrat.org/api/v2/defs/sources). |
| License | CC BY 4.0. Attribution required. Commercial and competition use are allowed. Share-alike is not required. |
| GEMS use | Allowed as an external **feature** prior for bedrock/geologic-map faults that are not already in the public USGS/INGENIOUS label raster. The novel channel is a candidate prior for the distance-weighted metric. It is not training truth and it is not the submission. |
| Code | `src/gems/macrostrat_faults.py`, `scripts/fetch_macrostrat_faults.py` |
| Cache | `data/external/macrostrat/*.geojson` (gitignored) or an explicit `--cache` path outside the repo |

#### Endpoint check (2026-12-01)

Fault **lines** are not on the two JSON routes that look like they might serve them:

| URL | Result |
|---|---|
| `https://macrostrat.org/api/v2/geologic_units/map` | HTTP 200. Map-unit **polygons** (`map_id`, lithology, ages). Formats include GeoJSON. No fault-line geometry. |
| `https://macrostrat.org/api/v2/maps/lines` | HTTP 404 `Cannot GET /maps/lines`. |
| `https://tiles.macrostrat.org/carto/{z}/{x}/{y}.mvt` | HTTP 200 `application/x-protobuf`. Layers `units` and `lines`. |

The `lines` layer fields observed on a Nevada tile (`z=10`, longitude `-117.5`, latitude `39`) are `line_id`, `source_id`, `descrip`, `name`, `direction`, `type`, `oriented`. `type` is a normalized string. That tile was 280 `fault` and 1 `thrust fault`. Geometries are tile-local LineStrings; the fetcher reprojects them to WGS84 and then to the grid CRS.

`/api/v2/mobile/map_query` returns the nearest line's attributes and a source citation, not the line geometry, so it is not the fetch path.

Default zoom is 11 (about 60 m at 39°N), finer than the 100 m GEMS cell, so a fault is not generalized away before Bresenham rasterization. The CLI tiles the WGS84 bbox and writes a 4-band float32 stack:

| Band | Name | Meaning |
|---|---|---|
| 1 | `macrostrat_fault_all` | One-pixel Bresenham centerline of Macrostrat fault lines |
| 2 | `macrostrat_fault_novel` | Those pixels whose Euclidean distance to the known-fault mask is **strictly greater** than `buffer_px` (default 1) |
| 3 | `macrostrat_dist_decay` | `max(1 - dist_px / 3, 0)`, the GEMS 3-pixel triangular kernel |
| 4 | `macrostrat_novel_dist_decay` | The same kernel on novel faults only |

Pass the full public existing-fault raster as `--known-faults-tif`. Do not rebuild that mask from a single CV fold's training labels: withheld Qfault pixels would then be marked novel and the feature would leak fold labels.

Offline GeoJSON `LineString` and `MultiLineString` files take the same rasterizer (`--local-geojson`) so a run does not depend on the tile server.

### USGS ComCat Earthquake Catalog (ANSS Comprehensive Catalog)

| Field | Record |
|---|---|
| Product | USGS ANSS Comprehensive Earthquake Catalog (ComCat) |
| Publisher | U.S. Geological Survey, Earthquake Hazards Program |
| Source URL | https://earthquake.usgs.gov/earthquakes/search/ |
| API | https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson |
| DOI | https://doi.org/10.5066/F7MS3QZH |
| License | Public domain. USGS-authored or produced earthquake catalogs are U.S. Government work, 17 USC §105. Policy: https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits |
| Attribution | U.S. Geological Survey, Earthquake Hazards Program, Advanced National Seismic System (ANSS) Comprehensive Earthquake Catalog (ComCat) |
| Redistribution | The catalog may be copied with the usual USGS credit. Do not commit query caches or derived rasters to this repo. |
| GEMS use | Allowed as an external **feature** prior: epicenter density and seismic-moment release on the EPSG:32611 100 m grid. Active corridors (Walker Lane, Central Nevada Seismic Belt) are a spatial prior for the distance-weighted metric. Not a label source and not the submission. |
| Code | `src/gems/seismicity_comcat.py`, `scripts/fetch_comcat_seismicity.py` |
| Cache | `data/external/comcat/` (gitignored) or an explicit `--cache` path outside the repo |

The query window is the template GeoTIFF's WGS84 bbox, default start `1970-01-01`, default minimum magnitude `1.0`, `eventtype=earthquake`. The FDSN service returns at most 20,000 events per request. The fetcher asks `format=count` first and splits on decade, then year, then month boundaries until each piece is under that cap, with retry and exponential backoff. `--local-geojson` rasterizes a Point FeatureCollection with no network so unit tests and offline runs do not call the service.

Moment on each pixel is the Hanks–Kanamori sum `10**(1.5*M + 9.1)` (N·m). The four float32 channels are:

| Band | Name | Meaning |
|---|---|---|
| 1 | `comcat_kde_fine` | Gaussian smooth (σ = 5 px = 500 m) of `log1p(count)` |
| 2 | `comcat_kde_broad` | The same counts at σ = 20 px = 2 km |
| 3 | `comcat_energy_log` | Gaussian-smoothed `log10` of the summed seismic moment |
| 4 | `comcat_coherence` | Structure-tensor coherence of `comcat_kde_fine` (aligned epicenter lineaments) |

## Not included

**No Nevada Bureau of Mines and Geology (NBMG) dataset is fetched or used without an explicit license clearance.**

Macrostrat `source_id` **466**, "Geologic Map of Nevada", is listed at `https://macrostrat.org/api/v2/defs/sources?source_id=466` with URL `https://data-nbmg.opendata.arcgis.com/search?collection=Dataset&q=geology` and **no license field**. The bibliographic line cites Stewart and Carlson (1978) as a USGS 1:500,000 map, but the distribution URL is the NBMG portal and the Macrostrat record does not state terms. The fetcher drops `source_id` 466 by default. `--include-unlicensed-sources` puts it back only after a written clearance is added to this ledger.

Other restricted or ambiguous-license products, including any direct NBMG download, state-survey file whose terms are non-commercial or unclear, and any INGENIOUS/GeoDAWN redistribution that is still marked "verify" below, stay out of training until a row in this ledger says otherwise.

Lines that remain after that filter are used because Macrostrat distributes the carto tiles under CC BY 4.0, not because each upstream survey was re-licensed by us. Keep the per-feature `source_id` in the GeoJSON cache so a later review can drop another source without refetching blindly.

## Earlier entries still requiring verification

These rows were already on the ledger. They are **not** cleared by the 2026-12-01 3DEP / Macrostrat decision above.

| Dataset | Source URL / DOI | Version/date | License / rights | Competition use allowed? | Redistributable? | Local path | Notes |
|---|---|---|---|---|---|---|---|
| USGS 3DEP DEM tiles linked by competition | `data/raw/tnm_items.json` (894 USGS TNM URLs) | downloaded 2026-09-23 | verify per source; prefer the public-domain 3DEP row above | expected for USGS-authored tiles; verify partner tiles | TBD | data/external/usgs-3dep | Links only. Tiles are not downloaded. |
| GeoDAWN source products | https://doi.org/10.5066/P93LGLVQ | 2024 release | verify | verify | verify | data/external/usgs-geodawn | Check exact product rights. |
| INGENIOUS compilation | https://doi.org/10.15121/1881483 | 2022 | verify | verify | verify | data/external/ingenious | Existing fault labels are masked in competition scoring. |
