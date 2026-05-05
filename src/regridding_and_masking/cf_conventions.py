## Helpers for CF conventions handling, e.g. for parsing CF attributes to identify lat/lon coordinates, etc.

import xarray as xr
import numpy as np


def add_cf_attributes_to_latlon(ds, lat_name="XLAT", lon_name="XLONG"):
    """Add CF attributes to a dataset for lat/lon coordinates."""
    if "XLAT" in ds.coords:
        ds["XLAT"].attrs.update(
            {
                "standard_name": "latitude",
                "units": "degrees_north",
                "axis": "Y",
            }
        )
    if "XLONG" in ds.coords:
        ds["XLONG"].attrs.update(
            {
                "standard_name": "longitude",
                "units": "degrees_east",
                "axis": "X",
            }
        )
    return ds


def add_crs_variable_to_latlon(ds, crs_name="crs"):
    """Add a CRS variable with CF attributes to the dataset."""
    crs = xr.DataArray(
        0,
        attrs={
            "grid_mapping_name": "latitude_longitude",
            "epsg_code": "EPSG:4326",
            "semi_major_axis": 6378137.0,
            "inverse_flattening": 298.257223563,
        },
    )
    ds[crs_name] = crs
    return ds


def create_cf_compliant_dataset(
    da,
    lat_name="XLAT",
    lon_name="XLONG",
    crs_name="crs",
    name="region_mask",
    long_name="region mask",
    title=None,
    source=None,
    history=None,
    fill_value=-1,
    flag_meanings=None,
):
    """Create a CF-compliant dataset from a DataArray with lat/lon coordinates."""
    if not flag_meanings:
        flag_meanings = " ".join(
            [f"region_{i}" for i in np.unique(da.values[da.values >= 0])]
        )  # Replace with real names in same order as flag_values
    da = da.astype("int16").fillna(fill_value)
    ds = da.to_dataset(name=name)
    ds = add_crs_variable_to_latlon(ds, crs_name=crs_name)
    ds[name].attrs.update(
        {
            "long_name": long_name,
            "grid_mapping": crs_name,
            "flag_values": np.unique(da.values[da.values >= 0]).astype(
                "int16"
            ),  # exclude fill
            "flag_meanings": flag_meanings,
        }
    )
    ds = add_cf_attributes_to_latlon(ds, lat_name=lat_name, lon_name=lon_name)
    ds.attrs.update(
        {
            "Conventions": "CF-1.8",
            "title": title if title else "Region Mask Dataset",
            "source": source if source else "Generated with regionmask/geopandas",
            "history": history
            if history
            else "Created at UAF/IARC on "
            + xr.coding.times.format_timestamp(np.datetime64("now")),
        }
    )
    return ds


def maskarray_to_netcdf(
    da,
    outpath,
    lat_name="XLAT",
    lon_name="XLONG",
    crs_name="crs",
    name="region_mask",
    long_name="region mask",
    title=None,
    source=None,
    history=None,
    fill_value=-1,
    flag_meanings=None,
):
    """Convert a masked array to a CF-compliant dataset."""
    outarray = create_cf_compliant_dataset(
        da,
        lat_name=lat_name,
        lon_name=lon_name,
        crs_name=crs_name,
        name=name,
        long_name=long_name,
        title=title,
        source=source,
        history=history,
        fill_value=fill_value,
        flag_meanings=flag_meanings,
    )
    encoding = {
        name: {"dtype": "int16", "_FillValue": np.int16(fill_value), "zlib": True},
    }
    outarray.to_netcdf(outpath, encoding=encoding)
