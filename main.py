#!/usr/bin/env Python
# coding=utf-8
from feature_encode import RNA_protein_coding
from feature_encode import feature_combined
import argparse as agp

def feature_encode_process(Afastapath,Interfilepath,Resultpath,Bfastapath=None):
    # calcuation ===========================================
    resultpath = Resultpath + '/RNA-pro/'
    RNA_protein_coding(Afastapath,Bfastapath,Interfilepath,resultpath)
    datapath = Resultpath  + '/RNA-pro/' +  'encoding_features'
    feature_combined(datapath,resultpath,com_num = 16)
def main():

    # External input parameters computation ---------------------------
    parser = agp.ArgumentParser()
    parser.add_argument('-a', '--Afastapath', help="The RNA fasta A file path.")
    parser.add_argument('-b', '--Bfastapath', default=None, help="The encoding fasta B file.")
    parser.add_argument('-l', '--Interfilepath', help="The label file. This file format is .csv format.")
    parser.add_argument('-o', '--Resultpath', help="The encoding result file path.")
    
    # Parse arguments (but only retain the 4 parameters)
    args = parser.parse_args()
    
    # Call the process function with the relevant arguments
    feature_encode_process( args.Afastapath, args.Interfilepath, args.Resultpath, args.Bfastapath)

if __name__ == '__main__':
    main()