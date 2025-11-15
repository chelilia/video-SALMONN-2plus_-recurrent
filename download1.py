import os
from pathlib import Path

# 设置下载目录到 data 目录下
script_dir = Path(__file__).parent
data_dir = script_dir / 'data'
cache_dir = data_dir / 'modelscope_cache'

# 创建缓存目录
cache_dir.mkdir(parents=True, exist_ok=True)

# 设置 ModelScope 和 HuggingFace 的缓存目录到 data 目录下
os.environ['MODELSCOPE_CACHE'] = str(cache_dir)
os.environ.setdefault('HF_HOME', str(data_dir / 'huggingface_cache'))
os.environ.setdefault('HF_DATASETS_CACHE', str(data_dir / 'huggingface_cache' / 'datasets'))

print(f"数据集将下载到: {cache_dir}")

from modelscope.msdatasets import MsDataset
from datasets import Dataset

try:
    # 尝试加载数据集，添加更多参数来处理 schema 问题
    print("正在加载训练集...")
    ds_train = MsDataset.load(
        'swift/cinepile', 
        split='train',
        download_mode='force_redownload',  # 强制重新下载以确保完整性
        keep_in_memory=False
    )
    print(f"✓ Train dataset size: {len(ds_train)}")
    
    print("正在加载测试集...")
    ds_test = MsDataset.load(
        'swift/cinepile', 
        split='test',
        download_mode='force_redownload',
        keep_in_memory=False
    )
    print(f"✓ Test dataset size: {len(ds_test)}")
    
except Exception as e:
    print(f"⚠️  使用 MsDataset.load 加载失败: {e}")
    print("\n尝试直接从已下载的 parquet 文件加载...")
    
    # 查找已下载的 parquet 文件
    downloads_dir = cache_dir / 'datasets' / 'downloads'
    train_files = list(downloads_dir.glob('*train*.parquet'))
    test_files = list(downloads_dir.glob('*test*.parquet'))
    
    if train_files or test_files:
        print(f"找到已下载的文件:")
        for f in train_files + test_files:
            print(f"  - {f.name}")
        
        # 尝试直接加载 parquet 文件
        try:
            if train_files:
                print(f"\n从 {len(train_files)} 个训练文件加载...")
                ds_train = Dataset.from_parquet([str(f) for f in train_files])
                print(f"✓ Train dataset size: {len(ds_train)}")
                print(f"  Columns: {ds_train.column_names}")
            
            if test_files:
                print(f"\n从 {len(test_files)} 个测试文件加载...")
                ds_test = Dataset.from_parquet([str(f) for f in test_files])
                print(f"✓ Test dataset size: {len(ds_test)}")
                print(f"  Columns: {ds_test.column_names}")
        except Exception as e2:
            print(f"⚠️  从 parquet 文件加载也失败: {e2}")
            print(f"\n数据文件已下载到: {downloads_dir}")
            print("您可以直接使用这些 parquet 文件")
    else:
        print(f"未找到已下载的文件，请检查: {downloads_dir}")

print(f"\n数据集缓存位置: {cache_dir}")
