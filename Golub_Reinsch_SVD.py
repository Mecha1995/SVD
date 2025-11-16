import numpy as np
import sys as system

np.set_printoptions(suppress=True, precision=15, linewidth= 120)

epsilon = np.finfo(np.float64).eps*10

def HouseholderVector(x):
    n = x.size
    sigma = x[1:n].dot(x[1:n])
    v = x.copy()
    v[0] = 1
    
    if n > 1:
        if sigma <= np.finfo(np.float64).eps and x[0] >= 0:
            beta = 0
        elif sigma <= np.finfo(np.float64).eps and x[0] < 0:
            beta = 2
        else:
            mu = np.sqrt(x[0]*x[0] + sigma)
            if x[0] <= 0:
                v[0] = x[0] - mu
            else:
                v[0] = -sigma / (x[0] + mu)
        beta = 2*v[0]*v[0]/(sigma+v[0]*v[0])
        v = v / v[0]
    else:
        beta = 0
        v = 0
    return beta, v
    
def Bidiagonalization(A):
    m, n = A.shape
    U = np.eye(m, m)
    V = np.eye(n, n)
    B = A.copy()
    for j in range(0, n): 
        beta, v = HouseholderVector(B[j:m,j])
        H1 = np.eye(m)
        H1[j:m, j:m] = np.eye(m-j) - beta*np.outer(v, v)
        B[j:m, j:m] = np.matmul(H1[j:m, j:m], B[j:m, j:n])
        #print(B[j:m, j:m].shape, H1[j:m, j:m].shape, B[j:m, j:n].shape)
        B[j+1:m, j] = 0.0
        U = np.matmul(U, H1)
        if j <= n - 3:
            beta, v = HouseholderVector(B.T[j+1:n,j])
            H2 = np.eye(n)
            H2[j+1:n, j+1:n] = np.eye(n-j-1) - beta*np.outer(v, v)
            B.T[j+1:n, j:m] = np.matmul(H2[j+1:n, j+1:n], B.T[j+1:n, j:m])
            #print(B.T[j+1:n, j:m].shape, H2[j+1:n, j+1:n].shape, B.T[j+1:n, j:m].shape)
            B[j, j+2:n] = 0.0
            V = np.matmul(V, H2)
    return U, B, V

def BlockB(B):
    m,n = B.shape
    q = 0
    for i in range(n-1, -1, -1):
        if B[i-1, i] == 0:
            q += 1
        else:
            break
    p = 0
    for i in range(0, n-q-1):
        if B[i, i+1] == 0:
            p = i+1
            break
    return p, q

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return array[idx]

def GivensR(B, i, j):
    n = B.shape[1]
    r = np.sqrt(B[i,j]**2 + B[j,j]**2)
    a = np.array([[B[i,j], B[j,j]],
              [B[j,j], -B[i,j]]])
    b = np.array([0, r])
    c, s = np.linalg.solve(a,b)
    G = np.eye(n)
    G[i,i] = c
    G[j,i] = -s
    G[i,j] = s
    G[j,j] = c

    return G

def Golub_Kahan(n, B, Q, P, p, q):
    # B11 = 0 if p == 0 else B[:p, :p]
    B22 = B[p:n-q, p:n-q]
    # B33 = 0 if q == 0 else B[-q:,-q:]
    
    C = B22[-2:,-2:].T @ B22[-2:,-2:]
    lambdaV = np.linalg.eigvals(C)
    mu = find_nearest(lambdaV, C[-1,-1])
    k = p
    alpha = B[k,k]**2 - mu
    beta = B[k,k]*B[k,k+1]
    for k in range(p,n-q-1):
        a = np.array([[alpha, -beta],
                  [beta, alpha]])
        b = np.array([np.sqrt(alpha*alpha + beta*beta), 0])
        c, s = np.linalg.solve(a, b)
        G = np.eye(n,n)
        G[k,k] = c
        G[k,k+1] = s
        G[k+1,k] = -s
        G[k+1,k+1] = c
        B = B @ G
        alpha = B[k,k]
        beta = B[k+1,k]
        a = np.array([[alpha, -beta],
              [beta, alpha]])
        b = np.array([np.sqrt(alpha*alpha + beta*beta), 0])
        c, s = np.linalg.solve(a, b)
        G = np.eye(n,n)
        G[k,k] = c
        G[k,k+1] = s
        G[k+1,k] = -s
        G[k+1,k+1] = c
        B = G.T @ B
        if k < n - 2:
            alpha = B[k,k+1]
            beta = B[k,k+2]
    return Q, B, P

def Golub_Reinsch(m, n, A):
    U, B, V = Bidiagonalization(A)
    #print((U @ B) @ V.T)
    B = B[0:n, 0:n]
    #print(B)
    q = 0
    while(q < n-1):
        for i in range(0, n-1):
            if np.abs(B[i, i+1]) < epsilon*(np.abs(B[i,i]) + np.abs(B[i+1, i+1])):
                B[i, i+1] = 0.0
        
        p, q = BlockB(B)
        if q == n:
            break
        zeroInDiagonal = False
        for i in range(p, n-q-1):
            if B[i,i] <= np.finfo(float).eps:
                zeroInDiagonal = True
                break
        if zeroInDiagonal:
            for j in range(i+1,n):
                B = GivensR(B, i, j) @ B
        else:
            U, B, V = Golub_Kahan(n, B, U, V, p, q)
    return B

a = np.array([[5,  -1,  -1,   6,   4,   0],
              [-3,   1,   4,  -7,  -2,  -3],
              [1,   3,  -4,   5,   4,   7],
              [0,   4,  -1,   1,   4,   5],
              [4,   2,   3,   1,   6,  -1],
              [3,  -3,  -5,   8,   0,   2],
              [0,  -1,  -4,   4,  -1,   3],
              [-5,   4,  -3,  -2,  -1,   7],
              [3,   4,  -3,   6,   7,   7]], dtype = np.float64)

A = np.block([[a, 2*a],
              [3*a, -a]])

#A = np.array([[3,2,2],[2,3,-2]], dtype = np.float64)

def mySVD(A):
    m,n = A.shape
    singularV = Golub_Reinsch(m, n, A)
    return singularV.diagonal()

SVDvalues = mySVD(A)
sing= np.linalg.svdvals(A)