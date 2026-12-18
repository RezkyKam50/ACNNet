python train.py --epochs 100 --loss_func tversky --batch_size 6 --topology 32 64 128 256 512 --ablate_only sar --version ProposedModel_SARAbl
python train.py --competition --epochs 100 --loss_func tversky --batch_size 6 --ablate_only sar --version CompModel_SARAbl
