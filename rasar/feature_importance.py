import pandas as pd
from rasar.prediction import ra_pred
from itertools import chain, combinations
import matplotlib.pyplot as plt
import numpy as np


#factorial calculator
def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result

#combination generator
def generate_combinations(lst, lnt=8):
    min_length = len(lst)-lnt
    all_combinations = chain.from_iterable(combinations(lst, r) for r in range(len(lst), min_length-1,-1))
    return [list(combo) for combo in all_combinations]

def summary_plot_cal(df1:pd.DataFrame, df2:pd.DataFrame):
        """
        df1: Importance file \n
        df2: Non-standardize input file (xtr) \n
        both files should not contain any response column"""
        std_df2 = (df2-df2.min())/(df2.max()-df2.min())
        abs_df1 = df1.abs()
        abs_df1_mean = abs_df1.mean()
        imp_fea = abs_df1_mean.sort_values(kind="mergesort")
        imp_fea1 = imp_fea.index.values.tolist()
        ndf1 = df1[imp_fea1].copy()
        ndf2 = std_df2[imp_fea1].copy()
        return ndf1, ndf2, imp_fea1



class ra_importance:

    def __init__(self, df1: pd.DataFrame): #df1 is the training set
        self.df1 = df1
        self.x_tr = df1.iloc[:,:-1]
        self.y_tr = df1.iloc[:,-1]
        self.ndes = len(self.x_tr.columns)
        self.ncomp = len(self.x_tr)

    
    def imp_calculation(self, method:str, ctc, ths, sigma=1.0, gamma=1.0, similarity_cutoff=0.0, p_mk=3, degree=3.0, coef0=1):
        if ths == None:
            ths = int(len(self.x_tr.columns.tolist())/4)
        else:
            ths = ths
        fea_list = self.x_tr.columns.tolist()
        n_fact = factorial(n=len(fea_list))
        fea_comb = generate_combinations(fea_list, lnt=ths)
        print(fea_comb)
        importance = []
        for i in fea_list:
            comb1 = [list(co) for co in fea_comb if str(i) in co]
            comb1_comp = [[item for item in sublist if item != str(i)] for sublist in comb1]
            cal_list=[]
            print(comb1)
            print(comb1_comp)
            for j,k in zip(comb1, comb1_comp):
                nxtr1 = self.x_tr[j].copy()
                nxtr1_comp = self.x_tr[k].copy()
                ndf1 = pd.concat([nxtr1, self.y_tr], axis=1)
                ndf1_comp = pd.concat([nxtr1_comp, self.y_tr], axis=1)
                pred1 = ra_pred(df1=ndf1, df2=ndf1).weighted_prediction(method=method, ctc=ctc, sigma=sigma,
                                                                        gamma=gamma, similarity_cutoff=similarity_cutoff,
                                                                        p_mk=p_mk, degree=degree, coef0=coef0)
                pred2 = ra_pred(df1=ndf1_comp, df2=ndf1_comp).weighted_prediction(method=method, ctc=ctc, sigma=sigma,
                                                                        gamma=gamma, similarity_cutoff=similarity_cutoff,
                                                                        p_mk=p_mk, degree=degree, coef0=coef0)
                pred1.fillna(0, inplace=True)
                pred2.fillna(0, inplace=True)
                delta_pred = ((factorial(n=len(k))*(factorial(n=len(fea_list)-len(k)-1)))/n_fact)*(pred1-pred2)
                cal_list.append(delta_pred)
            cal_df = pd.DataFrame(cal_list)
            marginal_contribution = (cal_df.T).sum(axis=1)
            importance.append(marginal_contribution)
        imp_df = pd.DataFrame(importance).T
        imp_df.columns=self.x_tr.columns.to_list()
        imp_df.index=self.x_tr.index.values
        return imp_df
            
    def plot_importance(self, imp_df, plot_type:str, color:str, index=0):
        if plot_type == "bar":
            plt.rcParams['font.family'] = 'Times New Roman' 
            plt.rcParams['font.size'] = 17 
            plt.figure(figsize=(12,10))
            abs_df1 = imp_df.abs()
            abs_df1_mean = abs_df1.mean()
            imp_fea = abs_df1_mean.sort_values(ascending=False, kind="mergesort")
            plt.bar(imp_fea.index.values.tolist(), imp_fea.values.tolist(), color=	"#4169E1", edgecolor="black")
            plt.title("Read Across Feature Importance", fontsize=23, fontweight='bold')
            plt.xlabel("Features", fontsize=17, fontweight='bold')
            plt.ylabel("Feature Importance", fontsize=17, fontweight='bold')
            plt.show()
        
        if plot_type == "summary":
            plt.rcParams['font.family'] = 'Times New Roman' 
            plt.rcParams['font.size'] = 17  
            plt.figure(figsize=(12,10))
            ndf1, ndf2, imp_fea1 = summary_plot_cal(df1=imp_df, df2=self.x_tr)
            num_points = len(ndf1)
            jitter_base = np.linspace(-0.2, 0.2, num_points)
            for i, feature_idx in enumerate(imp_fea1):
                print(feature_idx)
                y_values = i + np.sort(jitter_base) 
                plt.scatter(
                   ndf1[[feature_idx]],
                   y_values,
                   c=ndf2[[feature_idx]].values,
                   cmap=color,
                    edgecolors="k",
                    linewidth=0.3,
                    s=60
                )
            plt.title("Read Across Feature Importance", fontsize=23, fontweight='bold')
            plt.yticks(range(len(imp_fea1)), imp_fea1)
            plt.axvline(x=0, color="black", linestyle="-", linewidth=1)
            plt.xlabel("Feature Importance", fontsize=17, fontweight='bold')
            plt.ylabel("Features", fontsize=17, fontweight='bold')
            plt.show()
        if plot_type == "coefficient":
            plt.rcParams['font.family'] = 'Times New Roman' 
            plt.rcParams['font.size'] = 17
            plt.figure(figsize=(12,10))
            coefficients = imp_df.iloc[index]
            coefficient = coefficients.tolist()
            coef_colors = ["blue" if coef > 0 else "red" for coef in coefficients]
            plt.barh(coefficients.index.tolist(), coefficient, color=coef_colors, edgecolor="black", alpha=0.7)
            plt.axvline(x=0, color="black", linestyle="-", linewidth=1)
            plt.title(f"Read Across Feature Importance for Observation {index}", fontsize=23, fontweight='bold')
            plt.xlabel("Feature Contribution", fontsize=17, fontweight='bold')
            plt.ylabel("Features", fontsize=17, fontweight='bold')
            plt.show()
                


