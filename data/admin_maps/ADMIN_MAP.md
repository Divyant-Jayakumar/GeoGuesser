# Administrative Boundary Data

Source: [Natural Earth](https://www.naturalearthdata.com/), 1:10m Cultural
Vectors, public domain — no attribution legally required, credited here as
good practice.

Used to build the geocells: countries (admin-0) are the outer boundary that
cells never cross, and states/provinces (admin-1) are the smallest units,
merged together until each geocell has enough photos (see
`notebooks/1_build_dataset.ipynb`). The inference notebook also uses the
country borders to look up the true country when `labels.csv` has no
`country` column, and to draw the world map.

## Files expected here

- `ne_10m_admin_0_countries.geojson` — country boundaries. Country name
  column used by the pipeline: `ADMIN`.
- `ne_10m_admin_1_states_provinces.geojson` — state/province boundaries.
  Name column used by the pipeline: `name`.

## Download

- Official pages (shapefile format):
  - https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/
  - https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-1-states-provinces/
  - Convert with: `ogr2ogr -f GeoJSON output.geojson input.shp`
- Pre-converted GeoJSON (Natural Earth's own GitHub mirror):
  - `https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson`
  - `https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson`

## Versions used

Natural Earth versions each layer independently, so the two files here can
legitimately (and did, in this repo) land on different version numbers —
that's not a mismatch, just each layer's own most recent correction.

- `ne_10m_admin_0_countries.geojson` — version 5.1.1
- `ne_10m_admin_1_states_provinces.geojson` — version 5.1.0
