import pandas as pd
import numpy as np
from sklearn.metrics import DistanceMetric
from sklearn.metrics.pairwise import additive_chi2_kernel, chi2_kernel
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, sigmoid_kernel
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel, laplacian_kernel


def fragment_calculator(row1, row2):
    val1 = np.sum(row2)
    val2 = np.sum(row1)
    val3 = np.sum(row1 & row2)
    return val1, val2, val3


class ra_similarity:

    def __init__(self, des_tr: pd.DataFrame, des_te: pd.DataFrame):
        '''
        Pairwise Similarity Calculation:\n
        This class is used to calculate the pairwise similarity between\n training and test set compounds using various methods.\n
        des_tr: training descriptors \n
        des_te: testing descriptors 
        '''
        self.des_tr = des_tr
        self.des_te = des_te
        self.tr_comp = len(des_tr)#m
        self.te_comp = len(des_te)
        self.n_fea = len(des_tr.columns)

    
    def similarity_calculation(self, method:str, sigma=1.0, gamma=1.0, p_mk = 3, degree=3.0, coef0 = 1):
        '''
        method: similarity/distance method to be used for calculation\n
        sigma: sigma value for Gaussian Kernel\n
        gamma: gamma value for Laplacian Kernel, Chi2_Kernel, Polynomial Kernel, Sigmoid Kernel\n
        p_mk: p value for Minkowski Distance\n
        degree: degree value for Polynomial Kernel\n
        coef0: coef0 value for Polynomial Kernel, Sigmoid Kernel\n
         Supported Methods:\n
        1. Minkowski Distance\n
        2. Gaussian Kernel\n
        3. Laplacian Kernel\n
        4. Linear Kernel\n
        5. Polynomial Kernel\n
        6. Sigmoid Kernel\n
        7. SEuclidean Distance\n
        8. Euclidean Distance\n
        9. Mahalanobis Distance\n
        10. Hamming Distance\n
        11. Canberra Distance\n
        12. BrayCurtis Distance\n
        13. Matching Distance\n
        14. Kulsinski Distance\n
        15. RogersTanimoto Distance\n
        16. SokalMichener Distance\n
        17. SokalSneath Distance\n
        18. Cosine Similarity\n
        19. Tanimoto Coefficient\n
        20. Dice Coefficient\n
        21. Cosine Similarity (FP)\n
        22. Russell-rao Coefficient\n
        23. Forbes Coefficient\n
        24. Euclidean Distance (FP)\n
        25. Manhattan Distance (FP)\n
        26. Manhattan Distance\n
        27. Chebyshev Distance\n
        28. Chi2_Kernel\n
        29. Additive_Chi2\n
        '''
        similarity = []
        if method == "Minkowski Distance":
            dist = DistanceMetric.get_metric("minkowski", p=p_mk)
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1/(1+sim)
        elif method == "SEuclidean Distance":
            variance = self.des_tr.var()
            dist = DistanceMetric.get_metric("seuclidean", V=variance)
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1/(1+sim)
        elif method == "Euclidean Distance":
            dist = DistanceMetric.get_metric("euclidean")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1/(1+sim)
        elif method == "Mahalanobis Distance":
            V1 = np.cov(self.des_tr, rowvar=False)
            dist = DistanceMetric.get_metric("mahalanobis", V=V1)
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1/(1+sim)
        elif method == "Hamming Distance":
            dist = DistanceMetric.get_metric("hamming")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1/(1+sim)
        elif method == "Canberra Distance":
            dist = DistanceMetric.get_metric("canberra")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1/(1+sim)
        elif method == "BrayCurtis Distance":
            dist = DistanceMetric.get_metric("braycurtis")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1/(1+sim)

        elif method == "Matching Distance":
            dist = DistanceMetric.get_metric("matching")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1-sim

        elif method == "Kulsinski Distance":
            dist = DistanceMetric.get_metric("kulsinski")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1-sim
        
        elif method == "RogersTanimoto Distance":
            dist = DistanceMetric.get_metric("rogerstanimoto")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1-sim

        elif method == "SokalMichener Distance":
            dist = DistanceMetric.get_metric("sokalmichener")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1-sim
        
        elif method == "SokalSneath Distance":
            dist = DistanceMetric.get_metric("sokalsneath")
            sim = dist.pairwise(self.des_te, self.des_tr)
            similarity = 1-sim
        elif method == "Cosine Similarity":
            similarity = cosine_similarity(self.des_te, self.des_tr)
        elif method == "Linear Kernel":
            similarity = linear_kernel(self.des_te, self.des_tr)
        elif method == "Additive_Chi2":
            similarity = additive_chi2_kernel(self.des_te, self.des_tr)
        elif method == "Chi2_Kernel":
            similarity = chi2_kernel(self.des_te, self.des_tr, gamma=gamma)
        elif method == "Polynomial_Kernel":
            similarity = polynomial_kernel(self.des_te, self.des_tr, gamma=gamma, degree=degree, coef0=coef0)
        elif method == "Sigmoid_Kernel":
            similarity = sigmoid_kernel(self.des_te, self.des_tr, gamma=gamma, coef0=coef0)
        elif method == "Gaussian Kernel":
            similarity = rbf_kernel(self.des_te, self.des_tr, gamma=1/(2*(sigma**2)))
        elif method == "Laplacian Kernel":
            similarity = laplacian_kernel(self.des_te, self.des_tr, gamma=gamma)
        else:
            for i in range(len(self.des_te)):
                temp = []
                for j in range(len(self.des_tr)):
                    if method == "Tanimoto Coefficient" or method == "Soergel Distance":
                        a,b,c = fragment_calculator(row1=self.des_te.values[i], row2 = self.des_tr.values[j])
                        sim = c/(a+b-c)
                    if method =="Dice Coefficient":
                        a,b,c = fragment_calculator(row1=self.des_te.values[i], row2 = self.des_tr.values[j])
                        sim = (2*c)/(a+b)
                    if method == "Cosine Similarity (FP)":
                        a,b,c = fragment_calculator(row1=self.des_te.values[i], row2 = self.des_tr.values[j])
                        sim = c/((a*b)**0.5)
                    if method == "Russell-rao Coefficient":
                        a,b,c = fragment_calculator(row1=self.des_te.values[i], row2 = self.des_tr.values[j])
                        sim = c/self.tr_comp
                    if method == "Forbes Coefficient":
                        a,b,c = fragment_calculator(row1=self.des_te.values[i], row2 = self.des_tr.values[j])
                        sim = (c*self.tr_comp)/(a*b)
                    if method == "Euclidean Distance (FP)":
                        a,b,c = fragment_calculator(row1=self.des_te.values[i], row2 = self.des_tr.values[j])
                        sim = (a+b-(2*c))**0.5
                        sim = 1/(1+sim)
                    if method == "Manhattan Distance (FP)":
                        a,b,c = fragment_calculator(row1=self.des_te.values[i], row2 = self.des_tr.values[j])
                        sim = (a+b-(2*c))
                        sim = 1/(1+sim)
                    if method == "Manhattan Distance":
                        sim = sum(np.abs(self.des_te.values[i] - self.des_tr.values[j]))
                        sim = 1/(1+sim)
                    if method == "Chebyshev Distance":
                        sim = max(np.abs(self.des_te.values[i] - self.des_tr.values[j]))
                        sim = 1/(1+sim)
                    temp.append(sim)
                similarity.append(temp)

        sim_df = pd.DataFrame(similarity, index=self.des_te.index.values, columns=self.des_tr.index.values.tolist())
        return sim_df