from modelscope.msdatasets import MsDataset
ds =  MsDataset.load('OpenSound/AudioCaps', subset_name='default', split='train')
