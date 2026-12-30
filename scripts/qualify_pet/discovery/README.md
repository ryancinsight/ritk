# Find Enhanced PET candidates by instance

[IDC v26](https://github.com/ImagingDataCommons/idc-index-data/releases/tag/26.0.0)
covers 1,116,808 series. The [aggregation](https://github.com/ImagingDataCommons/idc-index-data/releases/download/26.0.0/idc_index.sql)
uses `ANY_VALUE(SOPClassUID)`. Assigning that class to every instance in a
series predicts 1,914,824 classic PET objects. A scan of the
[instance table](https://learn.canceridc.dev/data/organization-of-data/bigquery-tables)
finds 1,914,820. Filtering by modality also loses two series labelled CT.

## Reproduce

Use Python 3.13 and PyArrow 27.0.0. These commands read the
[public AWS export](https://learn.canceridc.dev/data/organization-of-data/files-and-metadata)
anonymously. Allow about 1.5 GB of metadata traffic. Each worker reads
the Parquet footer and the root SOPClassUID column across all row groups.
No DICOM images are downloaded.

```sh
cd scripts/qualify_pet/discovery
python test_idc.py -v
python audit_idc.py > idc-pet.json
```

For each shard, sum the multiplicities of its distinct class UIDs. The
sum must equal its row count. Require every numbered shard exactly once.
The total must equal the sum of instanceCount in the v26 series index
(SHA-256 `776043abf0734ae9e75f3309a78b37658cded0548a317257c02cc80ebd81bde8`).
The report binds each key, byte length and full histogram in shard order.
Its inventory digest covers those facts alone. A partial read or a changed
histogram fails before JSON publication.

| [DICOM class](https://dicom.nema.org/medical/dicom/current/output/chtml/part04/sect_B.5.html) | UID suffix | Instances |
| --- | --- | ---: |
| Classic PET | .128 | 1,914,820 |
| Legacy Converted Enhanced PET | .128.1 | 0 |
| Enhanced PET | .130 | 0 |
| All 40 classes | | 58,908,561 |

The baseline comes from independent HTTP range reads across 2,388 shards.
DuckDB also agrees on every class in complete shards 0, 642 and 2387.
For each new snapshot, recompute the independent counts and ordered
inventory digest before updating the pin. Review any reported shard for
source, redistribution terms, scanner export, paired CT or MR, timing and
dimension indices. Neither a UID nor the ORIGINAL label establishes
provenance. The result above applies only to v26.

## Other sources checked for [#1929](https://github.com/ryancinsight/ritk/issues/1929)

- Five CC BY 4.0 [CPTAC-SAR](https://doi.org/10.7937/tcia.2019.9bt23r95)
  PT series outside the v26 series index have 288 classic PET headers.
- In the [OpenNeuroPET archives](https://github.com/openneuropet/petdicoms/tree/65abf15b1bd10a974870e354a742fc3d5262ed72/sourcedata)
  all 6,868 Part 10 objects use classic PET.
- [Zenodo 3968290](https://doi.org/10.5281/zenodo.3968290) has two
  PMOD-derived .130 objects. Its CT objects lack a Frame of Reference UID.
  [#1964](https://github.com/ryancinsight/ritk/issues/1964) tracks the rejection tests.
- The [299-frame dcmjs file](https://github.com/dcmjs-org/dcmjs/blob/ae3b241a29904e8b2d89d64f570fb43adfa699a3/examples/data/QIICR_Test3/QIN_HEADNECK_024_PET_multiframe.dcm)
  references 299 classic PET objects and identifies DICOMzero as the writer.
  The [measured PET/CT tests](../README.md) also use converted inputs.

Keep these populations separate. None establishes a scanner-exported
Enhanced PET pair suitable for the two fusion orders and ROI comparison.
