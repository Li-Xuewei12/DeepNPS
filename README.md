# DeepNPS: A unified deep learning framework for proactive prediction of emerging psychoactive substances

```bash
conda env create -f deepnps.yml
conda activate deepnps
```

Our package was tested with `python=3.9`

Install the local DeepNPS source in editable mode:

```bash
python -m pip install -e .
```

### Data Preprocessing

To run preprocessing, your data has to follow a simple GuacaMol format (files `train.smiles`, `valid.smiles` and `test.smiles`, each containing SMILES strings, one per line). Then, you can preprocess the data by running

```
deepnps preprocess INPUT_DIR OUTPUT_DIR TRACE_DIR
```


### Training

Having stored some preprocessed data under `TRACE_DIR`, MoLeR can be trained by running

```
deepnps train MoLeR TRACE_DIR
```

### Unique-molecule generation

DeepNPS inference returns a requested number of unique, valid molecules:

```bash
deepnps sample MODEL_DIR NUM_UNIQUE_SMILES --unique
```

`MODEL_DIR` must be a directory containing exactly one trained `.pkl` model
file. Pass the directory, not the `.pkl` file itself.

For example, generate five unique molecules from the bundled historical
checkpoint:

```bash
deepnps sample \
  /xx/DeepNPS/deepnps/MODEL_DIR \
  5 \
  --unique \
  --num-workers 1 \
  --seed 0
```

Each decoded string is parsed by RDKit and normalized to canonical isomeric
SMILES. Invalid structures and structures already observed during the current
run are discarded immediately. DeepNPS continues sampling until exactly
`NUM_UNIQUE_SMILES` unique valid structures have been collected. Encoded
stereoisomers are treated as distinct molecules.

To keep the SMILES output separate from progress and quality-control
statistics:

```bash
deepnps sample MODEL_DIR 100 --unique \
  > nps.smi \
  2> nps.log
```

