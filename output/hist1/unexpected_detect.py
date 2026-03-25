import json
import pandas as pd
import sys
from pathlib import Path

# 导入categories
sys.path.insert(0, '/home/work/mllm_datas/zhengliang/video_classificaiton_latest')
from categories import CATEGORY_TAXONOMY

# 定义文件路径
parquet_input = '/home/work/mllm_datas/zhengliang/video_classificaiton_latest/output/hist1/sample_10000.parquet'
parquet_output = '/home/work/mllm_datas/zhengliang/video_classificaiton_latest/output/hist1/unexpect_data.parquet'
report_output = '/home/work/mllm_datas/zhengliang/video_classificaiton_latest/output/hist1/check_report.txt'

# 构建有效的一级和二级类目集合
valid_primary_categories = set(CATEGORY_TAXONOMY.keys())
valid_secondary_categories = {}
for primary, secondaries in CATEGORY_TAXONOMY.items():
    for secondary in secondaries:
        if primary not in valid_secondary_categories:
            valid_secondary_categories[primary] = set()
        valid_secondary_categories[primary].add(f"{primary}-{secondary}")

print("="*80)
print("视频分类有效性检查")
print("="*80)
print(f"\n加载CATEGORY_TAXONOMY:")
print(f"  - 一级类目数量: {len(valid_primary_categories)}")
print(f"  - 一级类目: {sorted(valid_primary_categories)}")

# 读取parquet文件
try:
    df = pd.read_parquet(parquet_input)
    print(f"\n成功读取parquet文件: {parquet_input}")
    print(f"  - 总记录数: {len(df)}")
except Exception as e:
    print(f"读取parquet文件失败: {e}")
    exit(1)

# 定义检查函数
def check_record(row):
    """检查单条记录，返回是否有问题和问题类型"""
    issues = []
    
    try:
        primary_cats = row.get('primary_categories', [])
        secondary_cats = row.get('secondary_categories', [])
        
        # 处理空数据
        if isinstance(primary_cats, float) or len(primary_cats) == 0:
            return ['empty_data']
        if isinstance(secondary_cats, float) or len(secondary_cats) == 0:
            return ['empty_data']
        
        # 找到最高confidence的primary和secondary
        max_primary = max(primary_cats, key=lambda x: x.get('confidence', 0))
        max_secondary = max(secondary_cats, key=lambda x: x.get('confidence', 0))
        
        primary_cat = max_primary.get('category', '')
        secondary_cat = max_secondary.get('category', '')
        
        # 检查1: 验证一级类目有效性
        if primary_cat not in valid_primary_categories:
            issues.append(f'invalid_primary_category:{primary_cat}')
        
        # 检查2: 验证二级类目有效性（格式和内容）
        if '-' not in secondary_cat:
            issues.append(f'invalid_secondary_format:{secondary_cat}')
        else:
            parts = secondary_cat.split('-', 1)
            if len(parts) == 2:
                sec_primary, sec_secondary = parts
                if sec_primary not in valid_primary_categories:
                    issues.append(f'invalid_secondary_primary:{sec_primary}')
                elif sec_primary not in valid_secondary_categories or secondary_cat not in valid_secondary_categories[sec_primary]:
                    issues.append(f'invalid_secondary_content:{secondary_cat}')
        
        # 检查3: 验证primary和secondary的一级类目一致性
        if '-' in secondary_cat:
            sec_primary = secondary_cat.split('-', 1)[0]
            if primary_cat != sec_primary:
                issues.append(f'primary_secondary_mismatch:{primary_cat}vs{sec_primary}')
        
        return issues
    except Exception as e:
        return [f'error:{str(e)}']

# 执行检查
print("\n开始检查...")
error_records = []
check_results = []

for idx, row in df.iterrows():
    issues = check_record(row)
    if issues:
        record = row.to_dict()
        record['issues'] = issues
        error_records.append(record)
        for issue in issues:
            check_results.append({
                'videoID': row.get('videoID', 'N/A'),
                'issue_type': issue.split(':')[0],
                'issue_detail': issue
            })

# 统计问题
print(f"\n检查完成!")
print(f"  - 总检查记录数: {len(df)}")
print(f"  - 有问题的记录数: {len(error_records)}")
print(f"  - 问题占比: {len(error_records)/len(df)*100:.2f}%")

# 统计各类问题
issue_stats = {}
for result in check_results:
    issue_type = result['issue_type']
    issue_stats[issue_type] = issue_stats.get(issue_type, 0) + 1

print(f"\n问题类型统计:")
for issue_type, count in sorted(issue_stats.items(), key=lambda x: -x[1]):
    pct = count / len(df) * 100
    print(f"  - {issue_type}: {count} 条 ({pct:.2f}%)")

# 保存有问题的记录到parquet
if error_records:
    error_df = pd.DataFrame(error_records)
    error_df.to_parquet(parquet_output, index=False)
    print(f"\n有问题的记录已保存到: {parquet_output}")
else:
    print(f"\n没有发现问题!")

# 生成详细报告
with open(report_output, 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("视频分类有效性检查报告\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"检查时间: {pd.Timestamp.now()}\n\n")
    
    f.write(f"总体统计:\n")
    f.write(f"  - 总记录数: {len(df)}\n")
    f.write(f"  - 有问题的记录数: {len(error_records)}\n")
    f.write(f"  - 问题占比: {len(error_records)/len(df)*100:.2f}%\n\n")
    
    f.write(f"问题分类统计:\n")
    for issue_type, count in sorted(issue_stats.items(), key=lambda x: -x[1]):
        pct = count / len(df) * 100
        f.write(f"  - {issue_type}: {count} 条 ({pct:.2f}%)\n")
    
    f.write(f"\n\n有问题的记录详情 (前50条):\n")
    f.write("-"*80 + "\n")
    
    for idx, result in enumerate(check_results[:50], 1):
        f.write(f"{idx}. videoID: {result['videoID']}\n")
        f.write(f"   问题: {result['issue_detail']}\n")

print(f"\n详细报告已保存到: {report_output}")

print("\n" + "="*80)
print("检查完成!")
print("="*80)
