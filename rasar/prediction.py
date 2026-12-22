import numpy as  np
import pandas as pd
from rasar.similarity import ra_similarity


#==================================Helper Functions==================================

def standerdization(df1, df2):
    mea=df1.mean()
    stdv=df1.std()
    ndf1=(df1-mea)/stdv
    ndf2=(df2-mea)/stdv
    return ndf1, ndf2

def data_sort(frame, id):#id is the index of the new data frame
    df_sorted = pd.DataFrame(frame.apply(lambda row: sorted(zip(frame.columns, row), 
                                                            key=lambda x: x[1], reverse=True), axis=1).tolist(), index=id)
    df_val = pd.DataFrame(frame.apply(lambda row: [x[1] for x in sorted(zip(frame.columns, row), 
                                                                        key=lambda x: x[1], reverse=True)], 
                                                                        axis=1).tolist(), index=id)
    df_sorted_columns = pd.DataFrame(frame.apply(lambda row: [x[0] for x in sorted(zip(frame.columns, row), 
                                                                                   key=lambda x: x[1], reverse=True)], 
                                                                                   axis=1).tolist(), index=id)
    
    return df_sorted, df_val, df_sorted_columns

mylist = ["Euclidean Distance", 
            "Gaussian Kernel", 
            "Laplacian Kernel",
            "Linear Kernel",
            "Polynomial_Kernel",
            "Sigmoid_Kernel",
            "Cosine Similarity",
            "Manhattan Distance",
            "Chebyshev Distance",
            "Minkowski Distance",
            "SEuclidean Distance",
            "Mahalanobis Distance",
            "Canberra Distance",
            "BrayCurtis Distance"]

def mse(df1:pd.DataFrame, df2:pd.DataFrame, max_ctc=10, obj="MAE"): 
    df1 = df1.iloc[:,0:max_ctc]
    df2 = df2.iloc[:,0:max_ctc]
    result = pd.DataFrame(index=df1.index)
    
    for i in range(len(df2.columns)):
        column_sum = pd.Series(0, index=df1.index)
        
        for j in range(len(df1.columns)):
            if j <= i:
                if obj =="MSE":
                    diff_squared = ((df2.iloc[:, i] - df1.iloc[:, j]) ** 2)
                elif obj =="MAE":
                    diff_squared = abs(df2.iloc[:, i] - df1.iloc[:, j])
                column_sum += diff_squared
        column_sum /= (i + 1)     
        result[i] = column_sum
    #result/=df2
    return result

def min_loc(df1:pd.DataFrame, df2:pd.DataFrame):  # df1 is the MSE matrix and df2 is the WAP matrix
    min_indices = []
    col2 = []
    corresponding_values = []

    for index, row in df1.iloc[:, 1:].iterrows():
        if row.isna().all():  # Check if all values in the row are NaN
            min_indices.append(None)
            corresponding_values.append(np.nan)  # Assign NaN instead of 0
            col2.append(np.nan)
        else:
            col_name = row.idxmin()
            corresponding_value = df2.loc[index, col_name]
            min_indices.append(col_name)
            corresponding_values.append(corresponding_value)
            col2.append(col_name + 1)

    pd_fr = pd.Series(corresponding_values, index=df1.index)
    ctc = pd.DataFrame(col2, index=df1.index, columns=["CTC"])
    
    return pd_fr, ctc

def auto_na(df1:pd.DataFrame, df2:pd.DataFrame, df3:pd.DataFrame, ctc_val:pd.DataFrame, ctc_max=10):
    """
    This function generate files for RA metrics calculation in the case of auto CTC \n
    df1: whole similarity matrix \n
    df2: whole weightage matrix \n
    df3: whole response matrix \n
    all the thress matrix have the sorted value along the row \n
    ctc_val: compound specific CTC for the prediction \n
    ctc_max: upper bound 
    """
    ndf1 = df1.iloc[:,0:ctc_max]
    ndf2 = df2.iloc[:,0:ctc_max]
    ndf3 = df3.iloc[:,0:ctc_max]
    for idx, col_idx in enumerate(ctc_val['CTC']):
        ndf1.iloc[idx, col_idx:] = np.nan
    ndf2 = ndf2.where(~ndf1.isna(), np.nan)
    ndf3 = ndf3.where(~ndf1.isna(), np.nan)
    return ndf1, ndf2, ndf3

def ra_met(wap:pd.DataFrame, sim_df:pd.DataFrame, weight:pd.DataFrame, res_df:pd.DataFrame, tr_mean:float):

    """
    This function return calculated metrics of read-across function \n
    wap: weighted average predicted values (have only one column) \n
    sim_df: similarity matrix used in the generation of prediction \n
    weight: weights used in the generation of prediction (Individual Similarity/Total Similarity) \n
    res_df: response matrix of close source compounds\n
    tr_mean: training set response mean (Experimental Value) \n 

    Return -> dictionary of the calculated RA metrics \n

    """


    #n_effective
    weitage2 = weight**2
    n_eff = ((weight.sum(axis=1))**2)/(weitage2.sum(axis=1))

    #sd_activity
    tem_nu = weight*((res_df.sub(wap.iloc[:,0], axis=0))**2)
    tem_nu_sum = tem_nu.sum(axis=1)
    sda_part1 = (tem_nu_sum)/(weight.sum(axis=1))
    sda_part2 = n_eff/(n_eff-1)
    sd_activity = pd.Series(np.sqrt(sda_part1*sda_part2))

    #cv_activity
    cv_activity = sd_activity.div(wap.iloc[:,0])

    #avg_similarity
    avg_similarity = sim_df.mean(axis=1)

    #sd_similarity
    sd_similarity = sim_df.std(axis=1)

    #cv_similarity
    cv_similarity = sd_similarity/avg_similarity

    #standard_error
    stand_error = sd_activity.div(np.sqrt(n_eff))

    #max_pos & maxpos_avgsim
    mp_res = res_df.copy()
    mp_res[mp_res<tr_mean] = np.nan
    mp_sim = sim_df.where(~mp_res.isna(), np.nan)
    max_pos = mp_sim.max(axis=1)
    max_pos.fillna(0, inplace=True)
    maxpos_avgsim = mp_sim.mean(axis=1)
    maxpos_avgsim.fillna(0, inplace=True)

    #max_neg & maxneg_avgsim
    ne_res = res_df.copy()
    ne_res[ne_res>=tr_mean] = np.nan
    ne_sim = sim_df.where(~ne_res.isna(), np.nan)
    max_neg = ne_sim.max(axis=1)
    max_neg.fillna(0, inplace=True)
    maxneg_avgsim = ne_sim.mean(axis=1)
    maxneg_avgsim.fillna(0, inplace=True)

    #abs_diff
    abs_diff = np.abs(max_pos-max_neg)

    #g and gm
    pos_frac = mp_sim.count(axis=1)/res_df.count(axis=1)
    pos_frac_diff = 2*np.abs(pos_frac-0.5)
    g_val = 1-pos_frac_diff
    gm_val = np.where(max_pos >= max_neg, pos_frac_diff, -pos_frac_diff)

    #derived metrics
    gm_avgsim = gm_val*avg_similarity
    gm_sdsim = gm_val*sd_similarity

    #sm1 and sm2
    sm1 = (max_pos-max_neg)/np.maximum(max_pos, max_neg)
    sm2 = (maxpos_avgsim -maxneg_avgsim)/avg_similarity


    #next gen error met
    #nem1
    diff = (res_df.sub(wap.iloc[:,0], axis=0)).abs()
    nem1 = diff.mean(axis=1)
    
    #nem2
    sq_diff = (res_df.sub(wap.iloc[:,0], axis=0))**2
    nem2 = sq_diff.mean(axis=1)
    

    met_dict = {
        "SD_Activity": sd_activity,
        "CV_Activity": cv_activity,
        "Avg_similarity": avg_similarity,
        "SD_similarity": sd_similarity,
        "CV_similarity": cv_similarity,
        "Standard_Error (SE)": stand_error,
        "MaxPos": max_pos,
        "PosAvgSim": maxpos_avgsim,
        "MaxNeg": max_neg,
        "NegAvgSim": maxneg_avgsim,
        "AbsDiff": abs_diff,
        "g": g_val,
        "gm": gm_val,
        "gm*AvgSim": gm_avgsim,
        "gm*SD_Similarity": gm_sdsim,
        "sm1": sm1,
        "sm2": sm2,
        "NEM1": nem1,
        "NEM2": nem2
    }
    return met_dict


    
#================================RA Prediction Class==================================

class ra_pred:

    def __init__(self, df1:pd.DataFrame, df2:pd.DataFrame):
        '''
        df1: training data frame with response variable in the last column \n
        df2: test data frame with or without response variable (if response variable is present, it should be in the last column)
        '''
        self.df1 = df1
        self.df2 = df2
        self.x_tr = df1.iloc[:,:-1]
        self.y_tr = df1.iloc[:,-1]
        self.xtr_len = len(self.x_tr)
        if len(df1.columns)==len(df2.columns):
            self.x_te = df2.iloc[:,:-1]
            self.y_te = df2.iloc[:,-1]
        else:
            self.x_te = df2

    def weighted_prediction(self, method:str, ctc, sigma=1.0, gamma=1.0, 
                            p_mk = 3, degree=3.0, coef0 = 1, similarity_cutoff=0.0, 
                            max_ctc=10, log_outp=False):
        '''
        method: similarity/distance method to be used for calculation\n
        ctc: CTC value to be used for prediction (can be "auto" or integer value)\n
        sigma: sigma value for Gaussian Kernel\n   
        gamma: gamma value for Laplacian Kernel, Chi2_Kernel, Polynomial Kernel, Sigmoid Kernel\n
        p_mk: p value for Minkowski Distance\n
        degree: degree value for Polynomial Kernel\n
        coef0: coef0 value for Polynomial Kernel, Sigmoid Kernel\n
        similarity_cutoff: similarity cutoff value for the selection of close source compounds (applicable only when ctc is an integer)\n
        max_ctc: upper bound for CTC value (applicable only when ctc is "auto")\n
        log_outp: whether to return the detailed output for RA metrics calculation (True/False)\n
        '''
        if method in mylist:
            des_tr, des_te = standerdization(df1=self.x_tr, df2=self.x_te)
            
            
        else:
            des_tr, des_te = self.x_tr, self.x_te
        sim = ra_similarity(des_tr=des_tr, des_te=des_te)
        sim1=sim.similarity_calculation(method=method, sigma=sigma, gamma=gamma, 
                                        p_mk=p_mk, degree=degree, coef0=coef0)
        if np.array_equal(sim1.index.values, sim1.columns.values):
            np.fill_diagonal(sim1.values, 0)
        else:
            pass
        sim2=sim1.copy()
        sim2.columns=self.y_tr.values.tolist()
        df_sort, sort_val, sort_col = data_sort(sim1, id=self.df2.index)
        df_sort_res, sort_val_res, sort_col_res = data_sort(sim2, id=self.df2.index)
        similarity_sum = sort_val_res.sum(axis=1)
        if ctc == "auto":
            wei = (sort_val_res.T/similarity_sum).T
            wei_res = wei*sort_col_res
            wei_res_cum = wei_res.cumsum(axis=1)
            wei_cum = wei.cumsum(axis=1)
            wap = wei_res_cum/wei_cum
            mse_cal = mse(sort_col_res, wap, max_ctc=max_ctc)
            yte_pred, ctc_cal = min_loc(mse_cal, wap.iloc[:,0:max_ctc])
            if log_outp == True:
                ramet_similarity, ramet_weitage, ramet_response = auto_na(df1=sort_val_res, df2=wei, 
                                                                          df3=sort_col_res, ctc_val=ctc_cal, 
                                                                          ctc_max=max_ctc)
            else:
                pass
        else:
            sort_val_res1=sort_val_res.iloc[:,0:ctc]
            sort_col_res1=sort_col_res.iloc[:,0:ctc]
            sort_val_res1 = sort_val_res1.mask(sort_val_res1 < similarity_cutoff, np.nan)
            single_value_rows = sort_val_res1.notna().sum(axis=1) == 1
            sort_val_res1 = sort_val_res1.mask(single_value_rows, np.nan)
            sort_col_res1 = sort_col_res1.where(~sort_val_res1.isna(), np.nan)
            wei1 = (sort_val_res1.T/similarity_sum).T
            wei_res1 = wei1*sort_col_res1
            wap=wei_res1.sum(axis=1)/wei1.sum(axis=1)
            yte_pred=wap
            ramet_similarity, ramet_weitage, ramet_response = sort_val_res1, wei1, sort_col_res1
        if log_outp == False:
            return yte_pred
        if log_outp == True:
            ra_metrics = ra_met(wap=pd.DataFrame(yte_pred), sim_df=ramet_similarity, 
                                weight=ramet_weitage, res_df=ramet_response, 
                                tr_mean=float(self.y_tr.mean()))
            ra_metrics_df = pd.DataFrame(ra_metrics, index=self.x_te.index.values)
            return yte_pred, ra_metrics_df, sort_col_res, sort_col

