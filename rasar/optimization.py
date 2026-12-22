import pandas as pd
import numpy as np
from rasar.prediction import ra_pred
from sklearn.model_selection import KFold
from itertools import product
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, cohen_kappa_score
from sklearn.metrics import mean_absolute_error, mean_squared_error



def ra_optimization(method: str, data: pd.DataFrame, parameters: dict, objective_function: str, cv_fold: int):
    """
    data: should have the arrangements like ID-Descriptors-Response
    parameters: Dictionary (having different descriptor combination)
    """
    folds = KFold(n_splits=cv_fold)
    
    # Generate all combinations
    keys = parameters.keys()
    values = parameters.values()
    combinations = [dict(zip(keys, v)) for v in product(*values)]
    
    results = []  # To store results
    
    for comb in combinations:
        split_results = []  # To store values for each fold
        
        for i, (train_index, test_index) in enumerate(folds.split(data), start=1):
            train_data = data.iloc[train_index]
            test_data = data.iloc[test_index]
            yte = test_data.iloc[:, -1]

            if method == "Gaussian Kernel":
                sigma_value = comb["Sigma"]
                ctc_value = comb["CTC"]
                threshold_value = comb["Threshold"]
                if ctc_value == "auto":
                    ctc_f = "auto"
                else:
                    ctc_f = int(ctc_value)
                ytep = ra_pred(df1=train_data, df2=test_data).weighted_prediction(method=method,
                                                                                  ctc=ctc_f,
                                                                                  similarity_cutoff=float(threshold_value),
                                                                                  sigma=float(sigma_value))
                
                
            elif method == "Laplacian Kernel" or method == "Chi2_Kernel":
                gamma_value = comb["Gamma"]
                ctc_value = comb["CTC"]
                threshold_value = comb["Threshold"]
                if ctc_value == "auto":
                    ctc_f = "auto"
                else:
                    ctc_f = int(ctc_value)
                ytep = ra_pred(df1=train_data, df2=test_data).weighted_prediction(method=method,
                                                                                  ctc=ctc_f,
                                                                                  similarity_cutoff=float(threshold_value),
                                                                                  gamma=float(gamma_value))
               
            elif method == "Minkowski Distance":
                p_value = comb["P_Value"]
                ctc_value=comb["CTC"]
                threshold_value = comb["Threshold"]
                if ctc_value == "auto":
                    ctc_f = "auto"
                else:
                    ctc_f = int(ctc_value)
                ytep = ra_pred(df1=train_data, df2=test_data).weighted_prediction(method=method,
                                                                                  ctc=ctc_f,
                                                                                  similarity_cutoff=float(threshold_value),
                                                                                  p_mk=int(p_value))
                
            elif method == "Polynomial_Kernel":
                degree_value = comb["Degree"]
                gamma_value = comb["Gamma"]
                coef0_value = comb["Coef0"]
                ctc_value = comb["CTC"]
                threshold_value = comb["Threshold"]
                if ctc_value == "auto":
                    ctc_f = "auto"
                else:
                    ctc_f = int(ctc_value)
                ytep = ra_pred(df1=train_data, df2=test_data).weighted_prediction(method=method,
                                                                                  ctc=ctc_f,
                                                                                  similarity_cutoff=float(threshold_value),
                                                                                  degree=float(degree_value),
                                                                                  gamma=float(gamma_value),
                                                                                  coef0=float(coef0_value))
                
            elif method == "Sigmoid_Kernel":
                gamma_value = comb["Gamma"]
                coef0_value = comb["Coef0"]
                ctc_value = comb["CTC"]
                threshold_value = comb["Threshold"]
                if ctc_value == "auto":
                    ctc_f = "auto"
                else:
                    ctc_f = int(ctc_value)
                ytep = ra_pred(df1=train_data, df2=test_data).weighted_prediction(method=method,
                                                                                  ctc=ctc_f,
                                                                                  similarity_cutoff=float(threshold_value),
                                                                                  gamma=float(gamma_value),
                                                                                  coef0=float(coef0_value))
                
            else:
                ctc_value = comb["CTC"]
                threshold_value = comb["Threshold"]
                if ctc_value == "auto":
                    ctc_f = "auto"
                else:
                    ctc_f = int(ctc_value)
                ytep = ra_pred(df1=train_data, df2=test_data).weighted_prediction(method=method,
                                                                                  similarity_cutoff=float(threshold_value),
                                                                                  ctc=ctc_f)
                


            
            # Compute the objective function
            if ytep.isna().any().any():
                cal_val = np.nan
            else:
                if objective_function == "MAE":
                    cal_val = mean_absolute_error(yte, ytep)
                elif objective_function == "MSE":
                    cal_val = mean_squared_error(yte, ytep)
                elif objective_function == "RMSE":
                    cal_val = np.sqrt(mean_squared_error(yte, ytep))
                elif objective_function == "accuracy":
                    ytep1 = (ytep >= 0.5).astype(int)
                    cal_val = accuracy_score(yte, ytep1)
                elif objective_function == "f1-score":
                    ytep1 = (ytep >= 0.5).astype(int)
                    cal_val = f1_score(yte, ytep1)
                elif objective_function == "MCC":
                    ytep1 = (ytep >= 0.5).astype(int)
                    cal_val = matthews_corrcoef(yte, ytep1)
                elif objective_function == "Cohen's Kappa":
                    ytep1 = (ytep >= 0.5).astype(int)
                    cal_val = cohen_kappa_score(yte, ytep1)
                else:
                    raise ValueError("Invalid objective function")

            split_results.append(cal_val)
        
        comb_result = comb.copy()
        for j, val in enumerate(split_results, start=1):
            comb_result[f"split_{j}"] = val  
        comb_result["Mean_Result"] = np.nanmean(split_results)  
        print(f"Completed combination: {comb_result}")
        
        results.append(comb_result)

   
    return pd.DataFrame(results)




        
