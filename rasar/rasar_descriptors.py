import pandas as pd
from rasar.prediction import ra_pred
import numpy as np

def calculate_descriptor(df1:pd.DataFrame, df2:pd.DataFrame, 
                         method:str, ctc, sigma=1.0, 
                         gamma=1.0, similarity_cutoff=0.0, 
                         p_mk=3, degree=3.0, coef0=1, log = True, data_fusion = True):
    
    wap_pred_tr, ra_meas_tr, __, __ = ra_pred(df1=df1, df2=df1).weighted_prediction(method=method, ctc=ctc, sigma=sigma,
                                                        gamma=gamma, similarity_cutoff=similarity_cutoff,
                                                        p_mk=p_mk, degree=degree, coef0=coef0, log_outp=log)
    wap_tr_df = pd.DataFrame(wap_pred_tr, columns=["RA_function"], index=df1.index.values)
    tr_met = pd.concat([wap_tr_df, ra_meas_tr], axis=1)
    wap_pred_te, ra_meas_te, __, __ = ra_pred(df1=df1, df2=df2).weighted_prediction(method=method, ctc=ctc, sigma=sigma,
                                                        gamma=gamma, similarity_cutoff=similarity_cutoff,
                                                        p_mk=p_mk, degree=degree, coef0=coef0, log_outp=log)
    wap_te_df = pd.DataFrame(wap_pred_te, columns=["RA_function"], index=df2.index.values)
    te_met = pd.concat([wap_te_df, ra_meas_te], axis=1)
    if data_fusion == True:
        tr_met = pd.concat([tr_met, df1.iloc[:,:-1]], axis=1)
        te_met = pd.concat([te_met, df2.iloc[:,:-1]], axis=1)
    return tr_met, te_met