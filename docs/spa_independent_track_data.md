# Independent geometry sources for Spa-Francorchamps

Source pages and service metadata checked on 11 December 2026. The most useful public sources are the Service public de Wallonie (SPW) 2024 orthophotos for visible limits and the 2021–2022 LiDAR for elevation checks. The current PICC topographic vectors may provide road edges and control features. The July 2024 FIA event documents establish the relevant layout and edge definition. The source checks did not establish a complete, publicly licensed July 2024 survey of the asphalt surface or banking.

## July 2024 configuration

The FIA Race Director's notes for 26–28 July say that white lines define the regulatory track edges. They list moved white lines at Turns 1, 7, 9, 13, 14 and 15, with kerb or drainage work at Turns 2–3 and 9. The June works resurfaced roughly 3.5 km in three sections, covering T17 through T2 across the lap seam, T4–T8 and T14–T15, plus parts of pit lane. An earlier road edge, a kerb, an outer asphalt edge and a race-day white line can represent different positions. [FIA Race Director's notes, sections 16 and 24](https://www.fia.com/sites/default/files/decision-document/2024%20Belgian%20Grand%20Prix%20-%20Race%20Director%27s%20Event%20Notes.pdf) · [Circuit works announcement](https://www.spa-francorchamps.be/en/news/445_the-circuit-de-spa-francorchamps-begins-resurfacing-almost-half-of-its-track-in-three-sections) · [June reopening notice](https://www.spa-francorchamps.be/fr/news/450_les-travaux-de-resurfacage-termines-le-circuit-de-spa-francorchamps-rouvre-ses-portes-ce-samedi-15-j)

## Public sources

| Source | Geometry, resolution and coordinate reference | Access, rights and 2024 applicability |
| --- | --- | --- |
| SPW 2024 orthophotos | Orthorectified RGB mosaic, 0.25 m ground pixel, Belgian Lambert 72 (EPSG:31370). SPW's catalogue gives no absolute planimetric accuracy figure for this mosaic. Paint, asphalt edges, kerbs and landmarks are candidates for visual inspection. Narrow edge paint can be subpixel, and shadows, contrast, mosaic joins and orthorectification can affect location picks. | Partial Wallonia coverage. Flights on 6 April and 10 August–21 September 2024 straddle the June work and July race. Check coverage and exact flight dates in the mesh and acquisition footprints before attaching the image to the event configuration. A Liège GeoTIFF package and a custom-area download are listed. CC BY 4.0 for the data, with attribution and identification of modifications. [Raster catalogue](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html) · [Flight dates](https://geoportail.wallonie.be/home/communaute-geomatique/actualites/a-la-une-main/geoportail-de-la-wallonie---actualites/les-photographies-aeriennes-orthophotos-2024-de-la-wallonie-sont-en-ligne.html) · [Tile metadata](https://geoportail.wallonie.be/catalogue/a10fa3b2-4122-42ae-a6ff-0745a082615f.html) |
| SPW LiDAR point cloud | Classified return points in 500 m LAZ tiles, approximately 6.8 points/m² over the campaign. ETRS89 / Belgian Lambert 2008 (EPSG:3812) and DNG/Ostend height (EPSG:5710). SPW lists nominal 0.12 m Z accuracy for the campaign. Local point density, interpolation and relative accuracy across a track section require separate checks. Inspect point classes and the flight stripes before fitting any cross sections. SPW uses its own classification mapping, including class 2 for ground and class 10 for bridges. | Public CC BY 4.0 with attribution. Use the tile index to identify flight dates and order a custom-area download. The 2021–2022 acquisitions predate the June 2024 work and may predate some 2022 works. Where dates and decks can be verified, the cloud supports historical elevation and crossfall checks. [Point cloud catalogue](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) · [Tile index](https://geoportail.wallonie.be/catalogue/218f0248-a265-4cac-878c-43029d6ada8a.html) · [Campaign specifications](https://geoportail.wallonie.be/lidar) |
| SPW LiDAR terrain and surface rasters | The DTM/MNT represents classified ground, and the DSM/MNS can include vegetation, structures and vehicles. Both have 0.5 m GeoTIFF grids and SPW reports approximately 0.5 m planimetric and 0.12 m absolute vertical accuracy. Lambert 2008 (EPSG:3812) and DNG height (EPSG:5710) per the formal CRS metadata. The DSM prose contains an inconsistent EPSG code. Verify the file's CRS tags on acquisition. | Public CC BY 4.0 with attribution. Subset GeoTIFF downloads, WMS and REST services are listed. The 2024 catalogue update describes local product corrections to the 2021–2022 data. Compare DTM and DSM profiles over clear segments and use points to distinguish the correct deck at crossings. [DTM catalogue](https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html) · [DSM catalogue](https://geoportail.wallonie.be/catalogue/5a4c28fe-d30c-493e-861e-a80ebc703b64.html) |
| SPW PICC topography | 3D vector cartography at 1:1,000, in EPSG:3812 or EPSG:31370. SPW describes general accuracy under 0.25 m. Road line layer 20 contains edge classes. Road surface layer 24 provides estimated XY/Z accuracy, survey method, modification dates and minimum/maximum width fields. Inspect the individual feature metadata and check the vertical reference of the download before using Z. | Public edition CC BY 4.0 with attribution and modification notice. The enhanced PICC-vTOPO edition is partner-only. REST layers and custom spatial downloads are listed. The public dataset is continuously updated, and the presence, completeness and survey epoch of the circuit edges remain unconfirmed. Compare identified edges with imagery and FIA's white-line definition. [PICC catalogue](https://geoportail.wallonie.be/catalogue/b795de68-726c-4bdf-a62a-a42686aa5b6f.html) · [Road lines](https://geoservices.wallonie.be/arcgis/rest/services/TOPOGRAPHIE/PICC_VDIFF/MapServer/20) · [Road surfaces](https://geoservices.wallonie.be/arcgis/rest/services/TOPOGRAPHIE/PICC_VDIFF/MapServer/24) |
| OpenStreetMap | Spa circuit relation 284560 is publicly listed, at version 23 with 32 members when checked. OSM node coordinates are WGS 84 longitude and latitude. The route can orient the overlay and check circuit topology. Survey accuracy, sampling density and dated white-line or 3D coverage are unspecified. | ODbL 1.0, with attribution and share-alike requirements for publicly used derivative databases. For a July 2024 snapshot use an historical extract and retain member-way and node versions as well as the relation version. Verify topology against the FIA map and keep separately sourced orthophoto-derived geometry traceable to its own provenance. [Spa relation](https://www.openstreetmap.org/relation/284560) · [OSM licence and attribution](https://www.openstreetmap.org/copyright) |
| Copernicus GLO-30 | Global DSM with nominal 30 m spacing, WGS 84 (EPSG:4326), EGM2008 heights (EPSG:3855). Provider specifications are under 4 m absolute vertical and under 6 m absolute horizontal error at the stated 90% levels. Coarse regional terrain context is the useful scale here. | 2011–2015 source acquisitions with local infilling. The global product has a free licence with specific notices for distribution and modifications. The provider documents available downloads and a restricted 30 m view service. [Product specifications and licence notices](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) · [View service update](https://dataspace.copernicus.eu/news/2026-8-25-copernicus-dem-30m-view-service-update) |
| FIA 2024 race map and event notes | July 2024 event layout, turn numbers, track-limit rules, pit layout and fixed features. The public PDFs supply diagram and topology information, with no numerical CRS or stated survey accuracy. Use to identify corners and distinguish raceway branches. | The PDFs are publicly readable. No open data redistribution licence was identified for their drawings. The FIA circuit dossier standard identifies richer engineering drawings with 3D centreline, edges and cross sections. Spa's corresponding 2024 survey files, CRS and permitted uses would need confirmation from the custodian. [FIA event map](https://www.fia.com/sites/default/files/decision-document/2024%20Belgian%20Grand%20Prix%20-%20Event%20Notes%20-%20Circuit%20Map%2C%20Pit%20Lane%20Drawing%20and%20Red%20Zones%20V2.pdf) · [2024 Appendix O, Supplement 1](https://www.fia.com/sites/default/files/appendix_o_2024_published_11.06.2024_0.pdf#page=30) |

Topcon describes scanned pre-milling geometry used for the earlier Raidillon and T8–T9 works with TdeuxR, Bodarwé and Dromo Circuit Design. This establishes that project-specific measurements existed for those works. The case study offers no underlying survey, measurement CRS, accuracy specification or redistribution licence. For the July 2024 surface, seek the circuit operator's as-built centreline, white lines, cross sections or a dated scan, with units, CRS, control accuracy, coverage, and written research and redistribution terms. [Topcon engineering case study](https://www.topconpositioning.com/be/fr/articles/un-rabotage-de-grande-precision-pour-le-circuit-de-spa-francorch)

## Reproduce the local Spa analysis

Use the nested repository root. The acquisition AOI is 5.958°–5.979° E
and 50.426°–50.448° N. Source files stay in the ignored
`cache/independent/spa`. Derived analysis stays in `outputs/independent/spa`.
The commands assume the prepared and frozen artifacts described in the
[reconstruction report](reconstruction_report.md) are present. On other
platforms use the corresponding virtual environment executable.

```powershell
$spaPython = '.\.venv\Scripts\python.exe'
& $spaPython -m pip install -e '.[dev,geo]'
& $spaPython -m scripts.acquire_spa_spw
& $spaPython -m scripts.acquire_spa_osm
& $spaPython -m scripts.acquire_spa_dtm
& $spaPython -m scripts.acquire_spa_historical_ortho
```

The acquisition commands reuse valid manifest entries and need network
access for missing files. The DTM downloader fetches only intersecting
blocks from four pinned COG archive members. Preserve the current OSM
cache when reproducing the recorded result. The public current relation
can change. The archived Overpass query requests 29 July 2024 at 00:00 UTC.
Official elevation pixels depend on the exact registration coordinates.

```powershell
& $spaPython -m scripts.register_reference
& $spaPython -m scripts.register_reference --osm cache/independent/spa/osm_relation_284560_2024-07-29.osm --output outputs/independent/spa/registration_osm_2024
& $spaPython -m scripts.sample_spa_relief
& $spaPython -m scripts.verify_spa_sources
```

The remaining computations run offline.

```powershell
$spaDtm = Get-ChildItem cache/independent/spa -Filter 'spw_dtm_*.tif' | Sort-Object Name | ForEach-Object FullName
$spaOrtho2022 = Get-ChildItem cache/independent/spa -Filter 'orthophoto_2022_map_*.tif' | Sort-Object Name | ForEach-Object FullName
& $spaPython -m scripts.spa_length_audit
& $spaPython -m scripts.inspect_spa_ortho --section 985 1095 --section 1280 1420 --section 2900 3030 --section 3680 3970 --section 4620 4730 --section 4920 5030 --section 5400 5530 --section 6150 6260 --section 6800 6935 --section 6920 7120 --offset-m 22
& $spaPython -m scripts.inspect_spa_ortho --images $spaOrtho2022 --title 'SPW orthophoto, 18 April 2022' --section 990 1076 --section 1280 1420 --section 3725 3870 --section 4920 5030 --section 6840 6960 --output outputs/independent/spa/orthophoto_2022
& $spaPython -m scripts.reconstruct_spa_boundaries
& $spaPython -m scripts.audit_spa_boundary_conflict
& $spaPython -m scripts.compare_spa_elevation --dtm $spaDtm
& $spaPython -m scripts.compare_spa_relief_points
& $spaPython -m scripts.estimate_spa_historical_surface
& $spaPython -m scripts.plot_spa_coverage
& $spaPython -m scripts.investigate_acceleration --registration-dir outputs/independent/spa/registration --relief-dir cache/independent/spa
& $spaPython -m scripts.investigate_acceleration --registration-dir outputs/independent/spa/registration_osm_2024 --output outputs/reconstruction/acceleration_anomaly_osm_2024
& $spaPython -m pytest -q
& $spaPython -m ruff check .
& $spaPython -m ruff format --check .
```

The five verified source manifests are `spw_fia_manifest.json`,
`osm_proj_manifest.json`, `spw_dtm_manifest.json`,
`spw_relief_manifest.json` and `spw_historical_ortho_manifest.json`.
They retain the exact URLs, access times, file hashes and spatial
metadata. Raw identify responses retain each sampling request. The
[geospatial report](spa_geospatial_reconstruction.md) documents the
acquired coverage and results.

## Manual source acquisition

1. Select **Téléchargement personnalisé** on the source's catalogue
   download tab. Supply the AOI above, Lambert 2008 (EPSG:3812), and
   LAS/LAZ for point data or GeoTIFF for height data. The portal sends the
   subset link by email. Save the original metadata and confirm that the
   heights are in DNG/Ostend. The tested provincial archive endpoint
   returned a full-file response to a range request. The Mapterhorn mirror supplies the bounded
   historical DTM clips used here. [SPW download workflow](https://geoportail.wallonie.be/telecharger) ·
   [LAZ source](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) ·
   [DSM source](https://geoportail.wallonie.be/catalogue/5a4c28fe-d30c-493e-861e-a80ebc703b64.html) ·
   [Original RGB/NIR imagery](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html)
2. The 50 m buffer of the provisionally registered lap intersects the
   following 15 LAZ tiles in `20kmN62E76`, about 488.14 MB by index.
   Use prefix `LIDAR_2021_2022_500m` and suffix `.laz` on each combination.
   All 24 AOI-intersecting tile footprints are in `lidar_tile_index.json`.

   | Northing index | Easting index |
   | --- | --- |
   | `N6250` | `E7630`, `E7635`, `E7640` |
   | `N6255` | `E7625`, `E7630`, `E7635`, `E7640` |
   | `N6260` | `E7630`, `E7635`, `E7640` |
   | `N6265` | `E7630`, `E7635`, `E7640` |
   | `N6270` | `E7630`, `E7635` |

3. Request July 2024 as-built centreline, both white lines, cross sections
   or a dated 3D scan, and surveyed timing or optical control features from
   the circuit custodian. Ask for the measurement dates, CRS, vertical
   reference, accuracy and permitted uses. The 2022 cloud can support
   historical deck and crossfall work after classification and epoch checks.
   Event-date control evidence is needed before adopting a July physical model.
   [Circuit dossier specification](https://www.fia.com/sites/default/files/appendix_o_2024_published_11.06.2024_0.pdf#page=30)
