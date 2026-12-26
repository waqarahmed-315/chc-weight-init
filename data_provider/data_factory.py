from pathlib import Path
from urllib.request import urlretrieve
from torch.utils.data import DataLoader
from .data_loader import Dataset_ETT_hour, Dataset_ETT_minute

def loaders(args):
    root = Path('data/ETT')
    file = root / (args.data + '.csv')
    if not file.exists() and args.download:
        root.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix('.part')
        urlretrieve('https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/' + file.name, tmp)
        tmp.replace(file)
    if not file.exists():
        raise FileNotFoundError(f'Provide {file} or use --download')
    cls = Dataset_ETT_hour if args.data.startswith('ETTh') else Dataset_ETT_minute
    def make(split):
        ds = cls(root_path=str(root), data_path=file.name, flag=split,
                 size=[args.seq_len, args.label_len, args.pred_len], features='MS',
                 target='OT', timeenc=1, freq=args.freq, inverse=False)
        return DataLoader(ds, batch_size=32, shuffle=split=='train', drop_last=True)
    return tuple(make(split) for split in ('train', 'val', 'test'))
