"""Sequence-to-22-descriptor engine ported from the supplied R descriptor platform."""
import json, os
import numpy as np
import pandas as pd

ROOT=os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(ROOT,'descriptor_tables.json'),encoding='utf-8') as f:
    DATA=json.load(f)
TABLES=DATA['tables']
AAINDEX=DATA['aaindex']
RESIDUE_MASS={'A':71.08,'R':156.19,'N':114.10,'D':115.09,'C':103.14,'Q':128.13,'E':129.12,'G':57.05,'H':137.14,'I':113.16,'L':113.16,'K':128.17,'M':131.19,'F':147.18,'P':97.12,'S':87.08,'T':101.11,'W':186.21,'Y':163.18,'V':99.13}
FEATURES=['HESH10','KARS160113','ST3','DPPS8','KARS160106','SIMZ760101','Molecular_Weight_Da','FASGAI3','VHSE2','CHAM830104','KARS160104','TSAJ990101','LEVM760106','HESH2','Cruciani2','T3','BLOSUM3','KARS160112','OOBM770104','YUTK870103','RADA880106','SUEM840102']

def validate_sequence(sequence):
    if not isinstance(sequence,str): raise ValueError('Sequence must be text.')
    seq=''.join(sequence.split()).upper()
    if not seq: raise ValueError('Sequence is empty.')
    invalid=sorted(set(seq)-set('ACDEFGHIKLMNPQRSTVWY'))
    if invalid: raise ValueError('Unsupported residue(s): '+', '.join(invalid)+'. Use the 20 standard amino-acid letters only; remove FASTA headers, gaps and stop symbols.')
    return seq

def _mean_table(seq, table, col):
    t=TABLES[table]
    aa=t['AA']; vals=t[col]
    lookup=dict(zip(aa,vals))
    return float(np.mean([lookup[x] for x in seq]))

def calculate_22(sequence):
    seq=validate_sequence(sequence)
    out={}
    out['HESH10']=_mean_table(seq,'HESH','HESH10')
    out['ST3']=_mean_table(seq,'ST','ST3')
    out['DPPS8']=_mean_table(seq,'DPPS','DPPS8')
    out['FASGAI3']=_mean_table(seq,'FASGAI','FASGAI3')
    out['VHSE2']=_mean_table(seq,'VHSE','VHSE2')
    out['HESH2']=_mean_table(seq,'HESH','HESH2')
    out['Cruciani2']=_mean_table(seq,'Cruciani','Cruciani2')
    out['T3']=_mean_table(seq,'T','T3')
    out['BLOSUM3']=_mean_table(seq,'BLOSUM','BLOSUM3')
    for acc in ['KARS160113','KARS160106','SIMZ760101','CHAM830104','KARS160104','TSAJ990101','LEVM760106','KARS160112','OOBM770104','YUTK870103','RADA880106','SUEM840102']:
        row=AAINDEX[acc]
        out[acc]=float(np.mean([row[x] for x in seq]))
    out['Molecular_Weight_Da']=float(sum(RESIDUE_MASS[x] for x in seq)+18.01528)
    return {k:out[k] for k in FEATURES}

def calculate_frame(sequences):
    return pd.DataFrame([calculate_22(s) for s in sequences],columns=FEATURES)
