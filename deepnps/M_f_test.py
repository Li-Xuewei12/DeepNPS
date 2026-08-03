import gzip
import pickle
import csv
from pathlib import Path


def extract_motifs_to_csv(metadata_path, output_csv_path):

    with gzip.open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    motif_vocab = metadata.get("motif_vocabulary")
    if not motif_vocab:
        raise ValueError("在metadata中未找到motif词汇表")


    motif_list = sorted(
        motif_vocab.vocabulary.items(),
        key=lambda x: x[1],
        reverse=False
    )

    csv_data = []

    csv_data.append(["SMILES", "Top", "name"])

    for idx, (smiles, _) in enumerate(motif_list, 1):

        frequency = metadata.get("motif_counts", {}).get(smiles, 0)
        motif_name = f"Motif{idx}"
        csv_data.append([smiles, frequency, motif_name])

    # 写入CSV文件
    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=",")
        writer.writerows(csv_data)

    print(f"已成功导出{len(motif_list)}个motif到 {output_csv_path}")


if __name__ == "__main__":

    metadata_path = r"D:\DeepNPS\deepnps\data-pre1024\TRACE_DIR\metadata.pkl.gz"

    output_csv_path = r"D:\DeepNPS\deepnps\result\motif_test\train_motif1024.csv"

    extract_motifs_to_csv(metadata_path, output_csv_path)