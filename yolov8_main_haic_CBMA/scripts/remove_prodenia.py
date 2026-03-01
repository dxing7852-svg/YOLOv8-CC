from pathlib import Path


def main():
    dataset_root = Path("dataset/Lizhi_Longyan_pest")
    target_class = 4  # Prodenia litura
    splits = ["train", "val", "test"]

    removed_line_count = 0
    reindexed_line_count = 0
    edited_labels = 0
    removed_label_files = 0
    removed_images = 0

    for split in splits:
        labels_dir = dataset_root / split / "labels"
        images_dir = dataset_root / split / "images"
        if not labels_dir.exists():
            continue
        for label_path in labels_dir.glob("*.txt"):
            with open(label_path, "r", encoding="utf-8") as f:
                lines = [line.rstrip() for line in f]

            new_lines = []
            changed = False

            for line in lines:
                if not line.strip():
                    continue
                parts = line.split()
                try:
                    cls = int(parts[0])
                except ValueError:
                    continue

                if cls == target_class:
                    removed_line_count += 1
                    changed = True
                    continue

                if cls > target_class:
                    cls -= 1
                    parts[0] = str(cls)
                    changed = True
                    reindexed_line_count += 1

                new_lines.append(" ".join(parts))

            if not new_lines:
                label_path.unlink()
                removed_label_files += 1
                image_path = images_dir / (label_path.stem + ".jpg")
                if image_path.exists():
                    image_path.unlink()
                    removed_images += 1
                continue

            if changed:
                edited_labels += 1

            with open(label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(new_lines) + "\n")

    print(f"Removed {removed_line_count} annotations of class {target_class}.")
    print(f"Reindexed {reindexed_line_count} annotations greater than class {target_class}.")
    print(f"Edited label files: {edited_labels}")
    print(f"Removed empty label files: {removed_label_files}")
    print(f"Removed images: {removed_images}")


if __name__ == "__main__":
    main()

