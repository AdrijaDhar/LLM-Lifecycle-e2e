KERNEL := adrijadhar/forge-training-smoke
BUNDLE := .kaggle-build

.PHONY: kaggle-build kaggle-sync kaggle-train kaggle-status kaggle-download
kaggle-build:
	python3 scripts/build_kaggle.py $(KERNEL) $(BUNDLE)

kaggle-sync: kaggle-build
	kaggle kernels push -p $(BUNDLE) --no-run

kaggle-train: kaggle-build
	kaggle kernels push -p $(BUNDLE)

kaggle-status:
	kaggle kernels status $(KERNEL)

kaggle-download:
	kaggle kernels output $(KERNEL) -p checkpoints/kaggle/smoke
