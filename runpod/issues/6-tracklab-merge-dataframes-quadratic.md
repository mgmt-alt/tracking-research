**Title:** `merge_dataframes` adds new rows one at a time: quadratic in detections, the detector step stalls on long videos

**Symptom**

On a 7,200-frame video with about 15 people a frame (about 108,000 detections), the pipeline sat in the detector step for many minutes with the GPU idle and the main process at 100% CPU. A stack dump showed it inside `merge_dataframes`. Measured on synthetic batches of 3,800 detections:

| | Time |
|---|---|
| tracklab `merge_dataframes`, 4 batches | 16.1 s, still growing quadratically |
| Patch below, 29 batches (110,200 rows) | 19.1 s |

**Cause** (`tracklab/engine/engine.py`)

```python
appended_piece = pd.concat([s.to_frame().T if type(s) is pd.Series else s for s in appended_piece])
...
new_index = set(appended_piece.index).difference(main_df.index)
for index in new_index:
    main_df.loc[index] = np.nan          # enlarges (copies) the whole frame once per new row
main_df.update(appended_piece)
```

Each `main_df.loc[index] = np.nan` on a new label enlarges the DataFrame, copying it. With one call per detection, that's O(n²). Converting each Series with `to_frame().T` adds a per-row cost on top.

**Patch**

```python
def merge_dataframes(main_df, appended_piece):
    if isinstance(appended_piece, pd.Series):
        appended_piece = pd.DataFrame(appended_piece).T
    elif isinstance(appended_piece, list):
        if not appended_piece:
            appended_piece = pd.DataFrame()
        elif all(type(s) is pd.Series for s in appended_piece):
            appended_piece = pd.DataFrame(appended_piece)        # rows named by Series.name
        else:
            appended_piece = pd.concat([s.to_frame().T if type(s) is pd.Series else s for s in appended_piece])
    new_columns = appended_piece.columns.difference(main_df.columns)
    main_df.loc[:, new_columns] = np.nan
    new_index = appended_piece.index.difference(main_df.index)
    if len(new_index):
        main_df = pd.concat([main_df, pd.DataFrame(np.nan, index=new_index, columns=main_df.columns, dtype=object)])
    main_df.update(appended_piece)
    return main_df
```

Checked against the current function on sample batches: same index, same columns, same column dtypes, same values. The one difference is that whole numbers in object columns stay `int` instead of becoming `float` (`0` rather than `0.0`). Row order differs, because the current code inserts in `set()` iteration order. With this patch, the full 7,200-frame run completed.

The same code is on main @ 5767e86.
