import numpy as np
import sys as system
import os
np.set_printoptions(suppress = True, precision = 2)

CONST_LOG_FILE_ = 'Log.txt'
if os.path.exists(CONST_LOG_FILE_):
    os.remove(CONST_LOG_FILE_)

def Log_this(Mat, filename, H):
    with open(filename, 'a') as History:
        np.savetxt(History, Mat, fmt= '%10.4f', delimiter= ',', newline= '\n', header= H)
        
def Logger(L, R, U, s, VT):
    
    Log_this(L, CONST_LOG_FILE_, "Left Rotation at " + str(it) + ".")
    Log_this(R, CONST_LOG_FILE_, "Right Rotation at " + str(it) + ".")
    
    Log_this(U, CONST_LOG_FILE_, "Left Accumulated Householder Reflector & Givens Rotation:")
    Log_this(np.diag(s, k = 0) + np.diag(e, k = 1), CONST_LOG_FILE_, "After Chasing the bulge " + str(it))
    Log_this(VT, CONST_LOG_FILE_, "Right Accumulated Householder Reflector & Givens Rotation:")
    
    Log_this([], CONST_LOG_FILE_, "i_down="+str(i_down)+" i_up="+str(i_up))
    Log_this(np.array([IsCloseMat(A, (U @ (np.diag(s, k = 0) + np.diag(e, k = 1))) @ VT)]), CONST_LOG_FILE_, "did U @ S @ VT = A, at it:" + str(it) + " with direction:" + str(direction) + " with method:" + QRmethod[method])
    
def History(On):
    if (On):
        Logger(L, R, U, s, VT)

class MachineConstant:
    def __init__(self, dtype):
        if not np.issubdtype(dtype, np.floating):
            raise TypeError("CLASS MACHINE CONSTANT OBJECT CAN ONLY BE FLOATING POINT TYPE.")

        info = np.finfo(dtype)
        self.beta = 2.0
        self.t = info.nmant + 1  # Total bits in the significand
        self.e_min = info.minexp
        self.e_max = info.maxexp
        self.eps = info.eps

        self.ULP = self.beta ** (1.0 - self.t)

        self.SAFEMIN = np.max([np.power(self.beta, self.e_min - 1.0), np.power(self.beta, 1.0 - self.e_max)])
        self.SAFEMAX = np.min([np.power(self.beta, 1.0 - self.e_min), np.power(self.beta, self.e_max - 1.0)])

        self.RTMIN = (self.SAFEMIN / self.ULP) ** 0.5
        self.RTMAX = (self.SAFEMAX * self.ULP) ** 0.5

        self.TSML = self.beta ** (0.5 * (self.e_min - 1.0))
        self.TBIG = self.beta ** (0.5 * (self.e_max + 1.0 - self.t))

        self.USML = self.beta ** (0.5 * (self.e_min - self.t))
        self.UBIG = self.beta ** (0.5 * (self.e_max - self.t + 1.0))

        self.SSML = self.beta ** (-0.5 * (self.e_min - self.t))
        self.SBIG = self.beta ** (-0.5 * (self.e_max - self.t + 1.0))

    def display(self):
        print(f"ULP = {self.ULP}")
        print(f"SAFEMIN = {self.SAFEMIN}")
        print(f"SAFEMAX = {self.SAFEMAX}")
        print(f"RTMIN = {self.RTMIN}")
        print(f"RTMAX = {self.RTMAX}")
        print(f"TSML(b) = {self.TSML}")
        print(f"TBIG(B) = {self.TBIG}")
        print(f"USML(s) = {self.USML}")
        print(f"UBIG(S) = {self.UBIG}")
        print(f"SSML = {self.SSML}")
        print(f"SBIG = {self.SBIG}")

def SIGN(X, Y):
    if Y < 0.0:
        s = -1.0
    else:
        s = 1.0
    return s * X

def SMSQRT(x, y):
    if x == 0:
        s = np.abs(y)
    elif y == 0:
        s = np.abs(x)
    else:
        w = np.max([np.abs(x), np.abs(y)])
        z = np.min([np.abs(x), np.abs(y)])

        if w > MC.TBIG:
            s = (1 / MC.SBIG) * np.sqrt((x * MC.SBIG)**2 + (y * MC.SBIG)**2)
        elif w < MC.TSML:
            s = (1 / MC.SSML) * np.sqrt((x * MC.SSML)**2 + (y * MC.SSML)**2)
        elif z < MC.TSML:
            s = w * np.sqrt(1 + (z / w)**2)
        else:
            s = np.sqrt(x**2 + y**2)

    return s

def Rotation(f, g):
    if g == 0.0:
        c = 1.0
        s = 0.0
        r = f
    elif f == 0.0:
        c = 0.0
        s = SIGN(1, g)
        r = np.abs(g)
    elif ((MC.RTMIN < np.abs(f)) and (np.abs(f) < MC.RTMAX)) and ((MC.RTMIN < np.abs(g)) and (np.abs(g) < MC.RTMAX)):
        d = np.sqrt(f * f + g * g)
        c = np.abs(f) / d
        s = SIGN(g, f) / d
        r = SIGN(d, f)
    else:
        u = np.min([MC.SAFEMAX, np.max([MC.SAFEMIN, np.abs(f), np.abs(g)])])
        fs = f / u
        gs = g / u
        d = np.sqrt(fs * fs + gs * gs)
        c = np.abs(fs) / d
        s = SIGN(gs, f) / d
        r = SIGN(d, f) * u
    return r, c, s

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
            mu = -SIGN(np.sqrt(x[0]*x[0] + sigma), x[0])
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
        beta, v = HouseholderVector(B[j:m, j])
        H1 = np.eye(m)
        H1[j:m, j:m] = np.eye(m-j) - beta*np.outer(v, v)
        B[j:m, j:m] = np.matmul(H1[j:m, j:m], B[j:m, j:n])
        B[j+1:m, j] = 0.0
        U = np.matmul(U, H1)
        if j <= n - 3:
            beta, v = HouseholderVector(B.T[j+1:n, j])
            H2 = np.eye(n)
            H2[j+1:n, j+1:n] = np.eye(n-j-1) - beta*np.outer(v, v)
            B.T[j+1:n, j:m] = np.matmul(H2[j+1:n, j+1:n], B.T[j+1:n, j:m])
            B[j, j+2:n] = 0.0
            V = np.matmul(V, H2)
    return U, B, V.T


def sigma_under_estimate(s, e, N):
    lambdav = np.zeros(N)
    muv = np.zeros(N)

    lambdav[N-1] = np.abs(s[N-1])
    for i in range(N-2, -1, -1):
        lambdav[i] = np.abs(s[i])*(lambdav[i+1]/(lambdav[i+1] + np.abs(e[i])))

    muv[0] = np.abs(s[0])
    for j in range(N-2):
        muv[j+1] = np.abs(s[j+1])*(muv[j]/(muv[j]+np.abs(e[j])))

    sigma_min = np.min([np.min(lambdav), np.min(muv)])
    return sigma_min


def block(e, N, thresh):
    i_up = N-1
    for i in range(N-2, -1, -1):
        if abs(e[i]) <= thresh:
            i_up = i
        else:
            break
    # the fuction has to break basically return
    if i_up == 0:
        return None, None, True

    i_prime = -1
    for j in range(i_up):
        if abs(e[j]) <= thresh:
            i_prime = j
        else:
            break
    i_down = i_prime + 1

    return i_up, i_down, False


def SLAV2(F,G,H,LM,RM) -> tuple:
    '''
    Computes singular value decomposition of 2 by 2 triangular matrix:

    [ CSL SNL] . [F G] .[CSR -SNR] = [SSMAX       0]
    [-SNL CSL]   [0 H] .[SNR  CSR]   [0       SSMIN]

    HERE, F, G, H ARE THE COMPONENTS OF BIDIAGONAL MATRIX. USE HOUSEHOLDER
    TRANSFORMATION TO ACHIEVE BIDIAGONALIZATION => A = UBV. SEE GOLUB
    & VAN LOAN
    Parameters
    ----------
    F : FLOAT64
        B[0,0]
    G : FLOAT64
        B[0,1]
    H : FLOAT64
        B[1,1]

    Returns
    -------
    SSMAX : FLOAT64
        MAX SINGULAR VALUE
    SSMIN : FLOAT64
        MIN SINGULAR VALUE
    CSL : FLOAT64
        LEFT ROTATION MATRIX COMPONENT
    SNL : FLOAT64
        LEFT ROTATION MATRIX COMPONENT
    CSR : FLOAT64
        RIGHT ROTATION MATRIX COMPONENT
    SNR : FLOAT64
        RIGHT ROTATION MATRIX COMPONENT

    '''
    EPS = np.finfo(np.float64).eps

    FT = F
    FA = np.abs(FT)
    HT = H
    HA = np.abs(H)
    PMAX = 1
    SWAP = HA > FA
    if SWAP:
        PMAX = 3
        TEMP = FT
        FT = HT
        HT = TEMP
        TEMP = FA
        FA = HA
        HA = TEMP
    GT = G
    GA = np.abs(GT)

    if GA == 0.0:
        SSMIN = HA
        SSMAX = FA
        CLT = 1.0
        CRT = 1.0
        SLT = 0.0
        SRT = 0.0
    else:
        GASMAL = True
        if GA > FA:
            PMAX = 2
            if (FA/GA) < EPS:
                GASMAL = False
                SSMAX = GA
                if HA > 1.0:
                    SSMIN = FA / (GA / HA)
                else:
                    SSMIN = (FA / GA) * HA
                CLT = 1.0
                SLT = HT / GT
                SRT = 1.0
                CRT = FT / GT
        if GASMAL:
            D = FA - HA
            if D == FA:
                L = 1.0
            else:
                L = D / FA

            M = GT / FT
            T = 2.0 - L
            MM = M * M
            TT = T * T
            S = np.sqrt(TT + MM)
            if L == 0.0:
                R = np.abs(M)
            else:
                R = np.sqrt(L*L + M*M)
            A = 0.5 * (S+R)
            SSMIN = HA / A
            SSMAX = FA * A
            if MM == 0.0:
                if L == 0.0:
                    T = SIGN(2.0, FT) * SIGN(1.0, GT)
                else:
                    T = GT / SIGN(D, FT) + M / T
            else:
                T = (M / (S + T) + M / (R + L)) * (1.0 + A)
            L = np.sqrt(T*T + 4.0)
            CRT = 2.0 / L
            SRT = T / L
            CLT = (CRT+SRT*M) / A
            SLT = (HT/FT)*SRT / A
    if SWAP:
        CSL = SRT
        SNL = CRT
        CSR = SLT
        SNR = CLT
    else:
        CSL = CLT
        SNL = SLT
        CSR = CRT
        SNR = SRT

    if PMAX == 1:
        TSIGN = SIGN(1.0, CSR) * SIGN(1.0, CSL) * SIGN(1.0, F)
    if PMAX == 2:
        TSIGN = SIGN(1.0, SNR) * SIGN(1.0, CSL) * SIGN(1.0, G)
    if PMAX == 3:
        TSIGN = SIGN(1.0, SNR) * SIGN(1.0, SNL) * SIGN(1.0, H)

    SSMAX = SIGN(SSMAX, TSIGN)
    SSMIN = SIGN(SSMIN, TSIGN * SIGN(1.0, F) * SIGN(1.0, H))
    
    LM[:] = np.array([CSL, SNL])
    SM = np.array([SSMAX, SSMIN])
    RM[:] = np.array([CSR, SNR])
    return SM

def smallest_singular_value(F, G, H):
    fa = np.abs(F)
    ga = np.abs(G)
    ha = np.abs(H)
    
    fhmn = np.min([fa, ha])
    fhmx = np.max([fa, ha])
    
    if fhmn == 0.0:
        ssmin = 0.0
        if fhmx == 0.0:
            ssmax = ga
        else:
            temp = np.max([fhmx, ga])
            temp2 = np.min([fhmx, ga]) / temp
            ssmax = temp * np.sqrt(1.0 + temp2 * temp2)
    else:
        if ga < fhmx:
            as_ = 1.0 + fhmn / fhmx
            at = (fhmx - fhmn) / fhmx
            au = (ga / fhmx) ** 2
            c = 2.0 / (np.sqrt(as_ * as_ + au) + np.sqrt(at * at + au))
            ssmin = fhmn * c
            ssmax = fhmx / c
        else:
            au = fhmx / ga
            if au == 0.0:
                ssmin = (fhmn * fhmx) / ga
                ssmax = ga
            else:
                as_ = 1.0 + fhmn / fhmx
                at = (fhmx - fhmn) / fhmx
                c = 1.0 / (np.sqrt(1.0 + (as_ * au) ** 2) + np.sqrt(1.0 + (at * au) ** 2))
                ssmin = (fhmn * c) * au * 2
                ssmax = ga / (2 * c)

    return ssmin

def accumulated_rotation(side, direction, m, n, i_down, i_up, mat, x_rot_seq):
    if direction == 1:
        if side == 'L':
            for i in range(i_up-1, i_down-1, -1):
                #print(str(i))
                tempcs = x_rot_seq[i][0]
                tempsn = x_rot_seq[i][1]

                for j in range(0, m, 1):
                    t1 = mat[j][i]
                    t2 = mat[j][i+1]
                    mat[j][i]     = tempcs * t1 - tempsn * t2
                    mat[j][i+1]   = tempsn * t1 + tempcs * t2
        elif side == 'R':
            for i in range(i_up-1, i_down-1, -1):
                tempcs = x_rot_seq[i][0]
                tempsn = x_rot_seq[i][1]

                for j in range(0, n, 1):
                    t1 = mat[i][j]
                    t2 = mat[i+1][j]
                    mat[i][j]     = tempcs * t1 - tempsn * t2
                    mat[i+1][j]   = tempsn * t1 + tempcs * t2
    elif direction == 0:
        if side == 'L':
            for i in range(i_down, i_up, 1):
                tempcs = x_rot_seq[i][0]
                tempsn = x_rot_seq[i][1]

                for j in range(0, m, 1):
                    t1 = mat[j][i]
                    t2 = mat[j][i+1]

                    mat[j][i]    = tempcs * t1 + tempsn * t2
                    mat[j][i+1]  =-tempsn * t1 + tempcs * t2 
        elif side == 'R':
            for i in range(i_down, i_up, 1):
                tempcs = x_rot_seq[i][0]
                tempsn = x_rot_seq[i][1]

                for j in range(0, n, 1):
                    t1 = mat[i][j]
                    t2 = mat[i+1][j]

                    mat[i][j]    = tempcs * t1 + tempsn * t2
                    mat[i+1][j]  = -tempsn * t1 + tempcs * t2 
                
def implicit_zero_shift_QR(direction, i_down, i_up, s, e, L, R):
    #print(direction)
    oldcs = 1.0
    oldsn = 1.0
    
    # downward
    if direction == 0:
        f = s[i_down]
        g = e[i_down]
        for i in range(i_down, i_up, 1):
            r, cs, sn = Rotation(f, g)
            R[i][0] = cs
            R[i][1] = sn
            if i != i_down:
                e[i-1] = oldsn * r
            f = oldcs * r
            g = s[i+1] * sn
            h = s[i+1] * cs
            r, cs, sn = Rotation(f, g)
            L[i][0] = cs
            L[i][1] = sn
            s[i] = r
            if i < i_up - 1:
                f = h
                g = e[i+1]
                oldcs = cs
                oldsn = sn
        e[i_up - 1] = h * sn
        s[i_up] = h * cs
        #return s, e
    # upward
    elif direction == 1:
        f = s[i_up]
        g = e[i_up-1]
        for i in range(i_up, i_down, -1):
            r, cs, sn = Rotation(f, g)
            L[i-1][0] = cs
            L[i-1][1] = sn
            if i != i_up:
                e[i] = oldsn * r
            f = r * oldcs
            g = s[i-1] * sn
            h = s[i-1] * cs
            r, cs, sn = Rotation(f, g)
            R[i-1][0] = cs
            R[i-1][1] = sn
            s[i] = r
            if i > i_down + 1:
                f = h
                g = e[i-2]
                oldcs = cs
                oldsn = sn
        e[i_down] = h*sn
        s[i_down] = h*cs
        #return s, e
        
def standard_shifted_QR(direction, i_down, i_up, s, e, L, R):
    # downward
    if direction == 0:
        shift = smallest_singular_value(s[i_down], e[i_down], s[i_down+1])
        f = (np.abs(s[i_down]) - shift) * (SIGN(1.0, s[i_down]) + shift / s[i_down])
        g = e[i_down]
        
        for i in range(i_down, i_up, 1):
            r, cs, sn = Rotation(f, g)
            R[i][0] = cs
            R[i][1] = sn
            if i != i_down:
                e[i-1] = r
            
            f = cs * s[i] + sn * e[i]
            e[i] = cs * e[i] - sn * s[i]
            g = s[i+1] * sn
            s[i+1] = cs * s[i+1]
            
            r, cs, sn = Rotation(f, g)
            L[i][0] = cs
            L[i][1] = sn
            s[i] = r
            f = cs * e[i] + sn * s[i+1]
            s[i+1] = s[i+1] * cs - e[i] * sn
            if i < i_up - 1:
                g = e[i + 1] * sn
                e[i + 1] = cs * e[i + 1]
                
        e[i_up-1] = f
        
    elif direction == 1:
        shift = smallest_singular_value(s[i_up - 1], e[i_up - 2], s[i_up])
        f = (np.abs(s[i_up]) - shift) * (SIGN(1.0, s[i_up]) + shift / s[i_up])
        g = e[i_up-1]
        
        for i in range(i_up, i_down - 1, -1):
            
            r, cs, sn = Rotation(f, g)
            L[i-1, 0] = cs
            L[i-1, 1] = sn
            
            if i < i_up:
                e[i] = r
            e[i-1] = cs * e[i - 1] - s[i] * sn
            s[i-1] = cs * s[i - 1]
            f = cs * s[i] + e[i - 1] * sn
            g = s[i - 1] * sn
            
            r, cs, sn = Rotation(f, g)
            R[i-1, 0] = cs
            R[i-1, 1] = sn
            
            s[i] = r
            f = cs * e[i - 1] + s[i-1] * sn
            s[i-1] = cs * s[i-1] - sn * e[i-1]
            if i < i_up:
                g = e[i - 2] * sn
                e[i-2] = cs * e[i - 2]
                
        e[i_down] = f
        
        
        
MC = MachineConstant(np.float64)

def genMatrix(M, N):
    x = np.abs(np.random.standard_cauchy(size=np.min([M, N])))
    singular_values = np.clip(x, 1e-10, 1000)
    print("singular values:")
    print(singular_values)
    singular_matrix = np.zeros(shape=(M,N))
    np.fill_diagonal(singular_matrix, singular_values, wrap= False)

    print(singular_matrix)
    Q = np.random.randn(M,N)
    Q1,_ = np.linalg.qr(Q)
    Q = np.random.randn(M,N)
    Q2,_ = np.linalg.qr(Q)
    
    print("Left Singular Vectors:")
    print(Q1)
    print("Right Singular Vectors:")
    print(Q2.T)

    return np.array(Q1 @ (singular_matrix @ Q2.T), np.float64)

def IsCloseMat(A, B, rtol=1e-12):
    if np.all(np.isclose(A, B, rtol)):
        return True
    else:
        return False    

m = 150
n = 150
A = genMatrix(m,n)

Log_this(A, CONST_LOG_FILE_, "Actual Matrix:")
U, B, VT = Bidiagonalization(A)
print(U )

Log_this(U, CONST_LOG_FILE_, "Left Accumulated Householder Reflector:")
Log_this(B, CONST_LOG_FILE_, "Bidiagonal Matrix:")
Log_this(VT, CONST_LOG_FILE_, "Right Accumulated Householder Reflector(Transposed):")

s = np.diag(B, k = 0).copy()
e = np.diag(B, k = 1).copy()

epsilon = np.finfo(np.float64).eps
underflow_threshold = system.float_info.min
tol = 100*epsilon
maxit = 3*n*n

sigma_min = sigma_under_estimate(s,e,n)
sigma_max = np.max([np.max(s), np.max(e)])
thresh = np.max([tol*sigma_min, maxit*underflow_threshold])

old_i_down = -1
old_i_up = -1
fudge = np.min([m, n])

L = np.zeros(shape = (n-1, 2))
R = np.zeros(shape = (n-1, 2))

it = 0
done = False

lam = np.zeros(n)
mu = np.zeros(n)

QRmethod = {0: "Zero Shift QR", 1: "Standard Shifted QR"}
method = -1


while not done:
    i_up, i_down, done = block(e, n, thresh)

    if old_i_down != i_down and old_i_up != i_up:
        if np.abs(s[i_down]) >= np.abs(s[i_up]):
            direction = 0  # direction down
        else:
            direction = 1 # direction up
            
    if i_up == i_down + 1:
        direction = 0
        s[i_down:i_up+1] = SLAV2(s[i_down], e[i_down], s[i_up], L[i_down:i_up+1], R[i_down:i_up+1])
        e[i_down] = 0.0
        done = True
    else:
        if direction == 0:
            # criterion 1b to e_{i_up - 1} 
            lam[i_up] = np.abs(s[i_up])
            if np.abs(e[i_up - 1]/lam[i_up]) <= tol:
                e[i_up - 1] = 0.0

            # criterion 1a to whole
            mu[i_down] = np.abs(s[i_down])
            for j in range(i_down, i_up):
                mu[j+1] = np.abs(s[j+1]) * (mu[j] / (mu[j] + np.abs(e[j])))
            for j in range(i_down, i_up):
                if np.abs(e[j]/mu[j]) <= tol:
                    e[j] = 0.0

        #direction up     
        else:
            # criterion 1a to e_{i_down}
            mu[i_down] = np.abs(s[i_down])
            if np.abs(e[i_down] / mu[i_down]) <= tol:
                e[i_down] = 0.0

            # criterion 1b to whole
            lam[i_up] = np.abs(s[i_up])
            for j in range(i_up-1, i_down-1, -1):
                lam[j] = np.abs(s[j]) * (lam[j+1]/ (lam[j+1] + np.abs(e[j])))
            for j in range(i_down, i_up):
                if np.abs(e[j] / lam[j+1]) <= tol:
                    e[j] = 0.0 
                
        if fudge * tol * sigma_min / sigma_max < MC.eps:
            shift = 0
        else:
            if direction == 0:
                sh = s[i_up]
                shift = smallest_singular_value(s[i_down], e[i_down], s[i_down+1])
            else:
                sh = s[i_down]
                shift = smallest_singular_value(s[i_up - 1], e[i_up - 2], s[i_up])
            if (shift/sh)**2 <= epsilon:
                shift = 0
            
        if shift == 0:
            method = 0
            if direction == 0:
                implicit_zero_shift_QR(direction, i_down, i_up, s, e, L, R)
                if np.abs(e[i_up - 1]) <= thresh:
                    e[i_up - 1] = 0.0
            else:
                implicit_zero_shift_QR(direction, i_down, i_up, s, e, L, R)
                if np.abs(e[i_down]) <= thresh:
                    e[i_down] = 0.0
        else:
            method = 1
            if direction == 0:
                standard_shifted_QR(direction, i_down, i_up, s, e, L, R)
                if np.abs(e[i_up-1]) <= thresh:
                    e[i_up - 1] = 0.0
            else:
                standard_shifted_QR(direction, i_down, i_up, s, e, L, R)
                if np.abs(e[i_down]) <= thresh:
                    e[i_down] = 0.0
                    
    accumulated_rotation('L', direction, m, n, i_down, i_up, U, L)
    accumulated_rotation('R', direction, m, n, i_down, i_up, VT, R)

    History(False)
    
    L[i_down:i_up, :] = 0.0
    R[i_down:i_up, :] = 0.0
    
    it = it + 1
    
    if it % 100 == 0:
        print(it, i_down, i_up)
               
NU, NSV, NVT = np.linalg.svd(A)