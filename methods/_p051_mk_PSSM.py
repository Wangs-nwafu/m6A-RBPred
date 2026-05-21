import sys
import os
import shutil
from Bio import SeqIO

def command_pssm(content, output_file, pssm_file):
    """调用 psiblast 生成 PSSM 文件"""
    os.system("./ncbi-blast-2.9.0+/bin/psiblast -query %s -db ./swissprot/swissprot -num_iterations 3 -out %s -out_ascii_pssm %s &" % (content, output_file, pssm_file))

def open_dir(path, dir_name):
    """创建或清空目录"""
    url = os.path.join(path, dir_name)
    if os.path.exists(url):
        shutil.rmtree(url)  # 删除目录及其内容
    os.makedirs(url)  # 创建新目录
    return url

def PSSM(proseq):
    """生成 PSSM 文件，不返回值"""
    # 设置输出目录
    base_dir = os.path.dirname(__file__)
    outdir_s = open_dir(os.path.join(base_dir, 'pssm'), 'S')  # 输入 FASTA 文件目录
    outdir_pssm = open_dir(os.path.join(base_dir, 'pssm'), 'PSSM')  # PSSM 文件目录
    outdir_new = os.path.join(base_dir, 'pssm', 'new')
    if not os.path.exists(outdir_new):
        os.makedirs(outdir_new)

    # 读取 FASTA 文件并生成单独的序列文件
    seq_dict = {seq.id: str(seq.seq) for seq in SeqIO.parse(proseq, 'fasta')}

    # 为每个序列生成 PSSM
    for seq_id, seq_content in seq_dict.items():
        input_file = os.path.join(outdir_s, f"{seq_id}.fasta")
        output_file = os.path.join(outdir_new, f"{seq_id}.out")
        pssm_file = os.path.join(outdir_pssm, f"{seq_id}.pssm")
        
        # 写入单序列 FASTA 文件
        with open(input_file, 'w') as f:
            f.write(f">{seq_id}\n{seq_content}\n")
        
        # 调用 psiblast 生成 PSSM
        command_pssm(input_file, output_file, pssm_file)
    
    # 原代码不等待文件生成完成，这里保持一致，但建议上层模块自行检查文件