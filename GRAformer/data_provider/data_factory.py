from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from data_provider.data_loader import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Pred

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
}


def data_provider(args, flag):
    """Build the dataset and loader for flag 'train', 'val', 'test' or 'pred'."""
    dataset_class = Dataset_Pred if flag == 'pred' else data_dict[args.data]
    data_set = dataset_class(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=1 if args.embed == 'timeF' else 0,
        freq=args.freq,
    )
    print(flag, len(data_set))

    # Dropping the last incomplete batch of 'val' and 'test' makes the metrics depend slightly on the
    # batch size. It is the protocol the published numbers were measured with, so it stays.
    batches = BatchSampler(
        SequentialSampler(data_set) if flag in ('test', 'pred') else RandomSampler(data_set),
        batch_size=1 if flag == 'pred' else args.batch_size,
        drop_last=flag != 'pred',
    )
    # Used as `sampler`, the batch sampler hands the dataset a whole list of indices, which it cuts
    # out in one indexing operation: about four times faster than collating the windows one by one.
    data_loader = DataLoader(
        data_set,
        sampler=batches,
        batch_size=None,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    return data_set, data_loader
