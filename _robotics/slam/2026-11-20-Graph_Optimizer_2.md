---
#order: 70
layout: single
title: "Graph SLAM Optimizer Tutorial 2"
date: 2026-11-20 14:00:00 +0900
#last_modified_at: 2021-11-15 14:39:23 +0900
is_post: True
excerpt: "학습"
topic: slam
related: false

tags:
  - SLAM
  - Graph_SLAM
  - GTSAM
  - G20
  - Robotics  
---

와... 이것도 미루고 미루다 이제사 다시 본다.. 큰일났네. 
자주 보면서 실습해야 하는데, 너무 띄엄띄엄 본다. 

어쨌든 이번엔 GTSAM과 G2O 를 가지고 실제 ROS2 환경에서 돌아가는것까지 실습해보고자 한다. 
해보고자하는건 Custom Factor, Robust Pose Graph, g2o/GTSAM 비교 결과, ROS2 연동 예제까지다. 


| Part | 주제 | 실습 환경 |
|---|---|---:|---|
| 1 | GTSAM 복습 및 Optimization 분석 | Python |
| 2 | Custom Factor 구현과 Jacobian | Python |
| 3 | Robust Optimization | Python |
| 4 | g2o 기본 사용법 | C++ |
| 5 | GTSAM vs g2o 비교 | C++ / Python |
| 6 | ROS2 Integration | ROS2 / C++ |




# 1. 지난시간 복습

1일차에는 GTSAM의 기본 API, Pose Graph Optimization, Gauss-Newton(GN)과 Levenberg-Marquardt(LM) 비교까지 진행했다.

따라서 오늘은 기본 개념을 반복하기보다 실험을 통해 Optimizer의 동작 원리를 확인하고, 새로운 최적화 문제를 직접 구현하는 방향으로 진행한다.  

이번 Part에서는 다음 다섯 가지를 확인한다.
1. graph.error()가 실제로 계산하는 값
2. Noise Model이 최적화 결과에 미치는 영향
3. Initial Guess와 최적화 결과의 관계
4. Prior Factor와 Gauge Freedom
5. GN과 LM이 비슷한 결과를 반환하는 이유

앞선 학습에서 GN과 LM의 차이가 예상보다 작았던 점도 연결해서 살펴보자. 

## 1.1. 최적화 목적함수 다시 살펴보기
GTSAM의 비선형 최소제곱 문제는 일반적으로 다음과 같이 표현할 수 있다.
$$
X^*=\arg\min_X \frac12
\sum_{k=1}^{M}
r_k(X)^T\Sigma_k^{-1}r_k(X)
$$

$X$: 최적화 변수
$r_k(X)$: k번째 Factor의 Residual
$\Sigma_k$: 측정 노이즈의 Covariance Matrix
$\Sigma_k^{-1}$: Information Matrix

GTSAM에서는 Gaussian Noise Model을 사용하는 경우 이 목적함수를 다음 API로 평가할 수 있다.

```python
graph.error(values)
```

이 값은 각 Factor의 whitened residual[^1] 제곱합에 $1/2$을 곱한 값이다.
(와.. 진자 지난번에 리뷰하고 너무 뜸을 오래들였네. 기억이 안난다.)

$$
E(X)=\frac12\sum_k
\|\Sigma_k^{-1/2}r_k(X)\|^2
$$

[^1] : 통계학 및 신호 처리(시계열 분석 등)에서 원래의 잔차(residual)에 포함된 자기상관(autocorrelation)이나 이분산성(heteroscedasticity)을 제거하여, 백색 잡음(white noise)처럼 변환한 잔차를 말한다. 다르게 말하면, 일반 잔차는 시점 간 상관관계가 있거나 분산이 일정하지 않을 수 있어 모델 진단이 어렵다. 이를 선형 변환(Whitening transformation)하여 평균이 0이고, 분산이 일정하며(보통 1), 서로 독립(무상관)인 상태로 만든다. 시계열 모델(ARIMA, Kalman Filter 등)의 적합도 검정, 이상치 탐지, GLS(일반화 최소제곱법)에서 모델 가정이 올바른지 확인할 때 주로 사용


따라서 graph.error()가 작아졌다는 것은 현재 설정된 측정 모델과 Noise Model에 대한 최적화 목적함수가 감소했다는 의미다. 반드시 Ground Truth와의 오차가 감소했다는 뜻은 아니다.

## 1.2. 간단한 Pose Graph Optimization

1일차에서는 17개 Pose를 사용했다.

이번에는 분석을 간단하게 하기 위해 5개 Pose로 구성된 작은 그래프를 사용한다. 

### Step 1. Factor Graph 생성

```python
import gtsam
import numpy as np
import matplotlib.pyplot as plt

from gtsam.symbol_shorthand import X

# -----------------------------
# 1. Factor Graph
# -----------------------------
graph = gtsam.NonlinearFactorGraph()

prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([0.01, 0.01, 0.01])
)

odom_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([0.1, 0.1, 0.05])
)

loop_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([0.05, 0.05, 0.03])
)

# Prior
graph.add(
    gtsam.PriorFactorPose2(
        X(0),
        gtsam.Pose2(0, 0, 0),
        prior_noise
    )
)

# Odometry
measurements = [
    (0, 1, 2.1, 0.0, 0.0),
    (1, 2, 2.0, 0.1, 0.0),
    (2, 3, 2.0, -0.1, 0.0),
    (3, 4, 2.1, 0.0, 0.0)
]

for i, j, dx, dy, dtheta in measurements:
    graph.add(
        gtsam.BetweenFactorPose2(
            X(i),
            X(j),
            gtsam.Pose2(dx, dy, dtheta),
            odom_noise
        )
    )

# Loop closure
graph.add(
    gtsam.BetweenFactorPose2(
        X(0),
        X(4),
        gtsam.Pose2(8.0, 0.0, 0.0),
        loop_noise
    )
)

print("Number of factors:", graph.size())
```

실행하면 다음과 같은 결과를 얻는다. 

<figure>
  <img src="/assets/images/2026-12-02-14-29-28.png" style="width:80% !important; height:auto;" alt="2026-12-02-14-29-28">
  <figcaption>2026-12-02-14-29-28</figcaption>
</figure>

구성된 그래프는 다음과 같다. 

<figure>
  <img src="/assets/images/2026-12-02-14-38-33.png" style="width:80% !important; height:auto;" alt="2026-12-02-14-38-33">
  <figcaption>2026-12-02-14-38-33</figcaption>
</figure>

엄밀히 말하면 마지막 제약은 시작점으로 되돌아오는 일반적인 Loop Closure가 아니라, 멀리 떨어진 두 Pose 사이의 추가 상대 위치 제약이다. 여기서는 그래프에 중복 제약을 추가해 최적화 효과를 관찰하기 위한 교육용 예제로 사용한다.  

Odometry 측정값을 모두 더하면 x 방향 이동량은 8.2m이다.

반면 추가 제약은 8.0m를 나타낸다.

따라서 측정값들 사이에 약간의 불일치가 존재합니다. 이 불일치를 잡아보자.  

### Step 2. Initial Guess 생성

```python
initial = gtsam.Values()

initial_poses = [
    (0.0, 0.0, 0.0),
    (2.3, 0.3, 0.05),
    (4.5, 0.4, 0.08),
    (6.6, 0.2, 0.03),
    (8.5, 0.5, 0.05)
]

for i, (x, y, theta) in enumerate(initial_poses):
    initial.insert(
        X(i),
        gtsam.Pose2(x, y, theta)
    )
```

초기값은 실제 측정값과 일치하지 않도록 설정했다.

따라서 Optimization을 실행하면 Pose가 수정될 것이다.

### Step 3. GN과 LM 실행

```python
# Gauss-Newton
gn_optimizer = gtsam.GaussNewtonOptimizer(
    graph,
    initial
)

gn_result = gn_optimizer.optimize()

# Levenberg-Marquardt
lm_optimizer = gtsam.LevenbergMarquardtOptimizer(
    graph,
    initial
)

lm_result = lm_optimizer.optimize()

# Error 비교
print("Initial Error:", graph.error(initial))
print("GN Final Error:", graph.error(gn_result))
print("LM Final Error:", graph.error(lm_result))
```
결과는 다음과 같다. 

<figure>
  <img src="/assets/images/2026-12-02-14-42-02.png" style="width:80% !important; height:auto;" alt="2026-12-02-14-42-02">
  <figcaption>2026-12-02-14-42-02</figcaption>
</figure>

에러간의 관계는 다음과 같다. 
$$
E_{\text{initial}}
>
E_{\text{GN}}
\approx
E_{\text{LM}}
$$
GN과 LM의 최종 결과가 거의 같게 나오는 것은 정상이다.

두 알고리즘은 서로 다른 업데이트 전략을 사용하지만, 충분히 수렴하면 동일한 지역 최소점에 도달할 수 있기 때문이다. 


### 시각화

```python
def extract_xy(values, n=5):
    return np.array([
        [
            values.atPose2(X(i)).x(),
            values.atPose2(X(i)).y()
        ]
        for i in range(n)
    ])

initial_xy = extract_xy(initial)
gn_xy = extract_xy(gn_result)
lm_xy = extract_xy(lm_result)

plt.figure(figsize=(10, 5))

plt.plot(
    initial_xy[:, 0],
    initial_xy[:, 1],
    'ko--',
    label='Initial'
)

plt.plot(
    gn_xy[:, 0],
    gn_xy[:, 1],
    'ro-',
    label='Gauss-Newton'
)

plt.plot(
    lm_xy[:, 0],
    lm_xy[:, 1],
    'b.--',
    label='Levenberg-Marquardt'
)

plt.axis('equal')
plt.grid(True)
plt.legend()
plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("Pose Graph Optimization")

plt.show()
```

최적화 결과를 이제 시각화하여 확인해보자. 

<figure>
  <img src="/assets/images/2026-12-02-14-50-54.png" style="width:80% !important; height:auto;" alt="2026-12-02-14-50-54">
  <figcaption>2026-12-02-14-50-54</figcaption>
</figure>

그리고 확인해보자. 

- Initial Pose가 최적화 과정에서 수정되었는가?
- GN과 LM의 결과가 거의 일치하는가?
- 마지막 Pose가 x=8.0m 부근으로 이동했는가?
- 중간 Pose도 함께 이동했는가?

추가 제약이 마지막 Pose에만 영향을 미치는 것이 아니라 Graph 전체의 최적화 변수에 영향을 미친다는 사실을 확인하자. 

## 1.3. Noise Model 변경

다른 부분은 남겨두고 아래 부분만 수정하자. 

```python
loop_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([0.05, 0.05, 0.03])
)
```
윗 부분의 코드를 찾아보자. 못찾으면 곤란하다. 

```python
loop_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([1.0, 1.0, 0.5])
)
```
Loop Closure의 표준편차를 크게 설정하면 어떤 일이 발생할까?

다음 두 가지를 생각해 보자.

Case A
$$
\sigma_{\text{loop}}=0.05
$$
Case B
$$
\sigma_{\text{loop}}=1.0
$$
x 방향 정보에 대한 Information Matrix의 가중치는 각각
$$
\Omega_A=\frac{1}{0.05^2}=400
$$
$$
\Omega_B=\frac{1}{1.0^2}=1
$$

즉, Case A의 해당 측정값은 Case B보다 400배 높은 가중치를 갖는다.

따라서 Case A에서는 추가 제약이 최적화 결과에 더 강한 영향을 미칠 것으로 예상할 수 있다.

이 실험은 GTSAM에서 Noise Model을 설정하는 것이 단순한 API 사용이 아니라 측정값에 대한 신뢰도를 정의하는 과정임을 보여준다.

참고로 Noise Model을 변경하면 목적함수 자체가 달라지므로, 서로 다른 Noise Model에서 얻은 graph.error() 값을 그대로 비교해 어느 결과가 더 정확한지 판단해서는 안 됩니다.

실제로 에러는 Case B가 작지만, 결과만 보고 판단해선 안된다는거다.  
<figure>
  <img src="/assets/images/2026-12-02-14-57-44.png" style="width:80% !important; height:auto;" alt="2026-12-02-14-57-44">
  <figcaption>2026-12-02-14-57-44</figcaption>
</figure>

## 1.4. Prior Factor의 역할

마지막 실습에서는 Prior Factor의 역할을 살펴보자.

현재 코드에는 다음 Factor가 존재한다.

```python
graph.add(
    gtsam.PriorFactorPose2(
        X(0),
        gtsam.Pose2(0, 0, 0),
        prior_noise
    )
)
```

이 Factor는 첫 번째 Pose에 기준 좌표계를 부여한다.

이것이 없다면, 상대 Pose 제약만 존재하는 Graph는 전체 경로를 회전하거나 평행이동해도 상대 측정값이 동일하게 유지된다.

이를 Gauge Freedom이라고 한다.

이제 실습이다. 

기존 Graph 생성 코드에서 Prior Factor를 제거하고 다시 최적화를 시도해보자.

예상되는 현상은 다음과 같다.
- 선형화된 문제의 Hessian에 영공간(null space)이 발생한다.
- 절대 위치와 방향이 유일하게 결정되지 않는다.
- Solver에 따라 특이행렬 오류가 발생하거나 임의의 기준 좌표계에 해당하는 해를 반환할 수 있다.
따라서 Graph Optimization에서는 Gauge Freedom을 처리하는 것이 중요하다.

실제 SLAM에서도 첫 번째 Pose를 고정하거나 적절한 Prior를 설정하여 기준 좌표계를 정의하는 경우가 많다.

결과는 에러가 뜬다. 

<figure>
  <img src="/assets/images/2026-12-02-15-02-26.png" style="width:80% !important; height:auto;" alt="2026-12-02-15-02-26">
  <figcaption>2026-12-02-15-02-26</figcaption>
</figure>

## 1.5. GN과 LM의 차이를 다시 정리

1일차에 GN과 LM 결과가 거의 같았던 이유를 다시 생각해 보자.

Gauss-Newton은 일반적으로 다음 선형 시스템을 푼.
$$
(J^TJ)\Delta x=-J^Tr
$$
여기서 $r$과 $J$는 whitening된 Residual과 Jacobian이라고 가정한다.

Levenberg-Marquardt는 Damping을 추가합니다.
$$
(J^TJ+\lambda D)\Delta x=-J^Tr
$$
여기서 $D$는 구현에 따라 단위행렬 또는 Hessian의 대각 성분을 이용한 행렬 등으로 설정된다.

핵심적인 차이는 다음과 같다.

| 특징 | GN | LM |
|---|---|---|
| 업데이트 | 선형화된 최소제곱 문제 | Damping이 추가된 문제 |
| 초기값 민감도 | 상대적으로 높을 수 있음 | 상대적으로 안정적인 경우가 많음 |
| 수렴 속도 | 좋은 초기값에서 빠를 수 있음 | Damping 조절에 영향받음 |
| 최종 결과 | 동일한 최소점에 도달 가능 | 동일한 최소점에 도달 가능 |

이번처럼 초기값이 적절하고 문제가 잘 정의된 경우에는 결과 차이가 거의 나타나지 않을 수 있다.

GN과 LM의 차이를 제대로 관찰하려면 최종 Pose만이 아니라 반복 과정에서의 Error 변화와 Step 크기를 분석해야 한다.



# 2. GTSAM Custom Factor 구현

Part 1에서는 GTSAM에서 제공하는 PriorFactorPose2, BetweenFactorPose2 등을 사용해 Pose Graph Optimization을 수행했다.

Part 2에서는 새로운 측정 모델을 직접 Factor로 구현하는 방법을 학습한다.

핵심 학습 목표는 다음과 같다.
1. 측정 모델로부터 Residual을 정의한다.
2. Residual의 Analytical Jacobian을 유도한다.
3. GTSAM의 CustomFactor를 구현한다.
4. Numerical Jacobian으로 구현 정확성을 검증한다.
5. Custom Factor를 기존 Pose Graph에 추가하여 최적화를 수행한다.
최종적으로 다음 과정을 직접 구현할 수 있어야 한다.

$$
\text{Measurement}
\rightarrow
\text{Residual}
\rightarrow
\text{Jacobian}
\rightarrow
\text{Custom Factor}
\rightarrow
\text{Optimization}
$$

## 2.1. Range Measurement Factor

### 문제 정의
2D 공간에 로봇과 위치가 알려진 Landmark가 존재한다고 가정한다.

로봇의 상태는 다음과 같다.
$$
\mathbf{x}=
\begin{bmatrix}
x\\y\\\theta
\end{bmatrix}
$$
Landmark의 위치는 다음과 같다.
$$
\mathbf{l}=
\begin{bmatrix}
l_x\\l_y
\end{bmatrix}
$$
로봇은 Landmark까지의 거리를 측정할 수 있다.

예를 들어 UWB Range Sensor 또는 거리 센서를 생각할 수 있다.

측정 모델은 다음과 같다.
$$
\boxed{
h(\mathbf{x},\mathbf{l})
=
\sqrt{(x-l_x)^2+(y-l_y)^2}
}
$$
실제 측정값은 노이즈를 포함한다.
$$
z=h(\mathbf{x},\mathbf{l})+\epsilon
$$
$$
\epsilon\sim\mathcal N(0,\sigma^2)
$$

### Residual 정의

예측 거리와 측정 거리의 차이를 Residual로 정의한다.
$$
r(\mathbf{x})=
\sqrt{(x-l_x)^2+(y-l_y)^2}-z
$$
최적화 목적함수는 다음과 같다.
$$
E(\mathbf{x})=
\frac12\sum_{i=1}^{N}
\frac{r_i(\mathbf{x})^2}{\sigma_i^2}
$$
여기서는 Landmark 위치를 알고 있다고 가정하므로 최적화 변수는 로봇 Pose뿐이다.

참고: 실제 GTSAM에는 RangeFactor 계열의 Factor가 존재한다. 이번 실습에서 Custom Factor를 사용하는 이유는 기존 Factor가 없어서가 아니라 측정 모델과 Jacobian을 직접 구현하는 방법을 익히기 위해서다.

## 2.2. Analytical Jacobian 유도

Custom Factor 구현에서 가장 중요한 부분이다.

우선 다음과 같이 정의한다.
$$
d_x=x-l_x
$$
$$
d_y=y-l_y
$$
$$
d=\sqrt{d_x^2+d_y^2}
$$
Residual은
$$
r=d-z
$$
이다.

일반적인 좌표계에서 각 변수에 대해 편미분하면 다음과 같다.
$$
\frac{\partial r}{\partial x}
=
\frac{d_x}{d}
$$
$$
\frac{\partial r}{\partial y}
=
\frac{d_y}{d}
$$
$$
\frac{\partial r}{\partial\theta}=0
$$
따라서 전역 좌표에 대한 Jacobian은
$$
\boxed{
J_{\text{global}}=
\begin{bmatrix}
\frac{d_x}{d} &
\frac{d_y}{d} &
0
\end{bmatrix}
}
$$
이다.

### One More Thing

GTSAM의 Pose2 Jacobian은 단순한 전역 좌표 $(x,y,\theta)$에 대한 미분과 다르다.

GTSAM은 Pose2를 업데이트할 때 로컬 접공간(tangent space)의 변위를 사용한다.
$$
T_{\text{new}}
=
T\operatorname{Exp}(\delta)
$$
따라서 Jacobian도 로컬 변위 $\delta$를 기준으로 계산해야 한다. borglab.github.io

로봇의 회전행렬을
$$
R(\theta)=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix}
$$
라고 하면, 최종 Jacobian은 다음과 같다.
$$
\boxed{
J_{\text{local}}
=
\begin{bmatrix}
\frac{d_x\cos\theta+d_y\sin\theta}{d}
&
\frac{-d_x\sin\theta+d_y\cos\theta}{d}
&
0
\end{bmatrix}
}
$$
이는 다음 관계로 계산할 수 있다.
$$
J_{\text{local}}
=
J_{\text{global}}
\begin{bmatrix}
R(\theta)&0\\
0&1
\end{bmatrix}
$$
이번 실습에서는 이 Jacobian을 직접 구현하고 Numerical Jacobian과 비교한다.

## 2.3. 실습 1. Custom Factor 최소 구현

먼저 하나의 로봇 Pose와 하나의 Landmark를 사용한다.

### Step 1. 실습 데이터 정의
```python
import numpy as np
import gtsam

from gtsam.symbol_shorthand import X

# Landmark 위치
landmark = np.array([5.0, 3.0])

# 실제 로봇 위치
true_pose = gtsam.Pose2(2.0, 1.0, 0.3)

# 실제 거리
true_range = np.linalg.norm(
    np.array([true_pose.x(), true_pose.y()]) - landmark
)

# 거리 측정 노이즈
sigma = 0.1

rng = np.random.default_rng(42)

measured_range = true_range + rng.normal(0, sigma)

print("True range:", true_range)
print("Measured range:", measured_range)
```

이 코드에서는 Ground Truth가 존재하므로 최적화 결과의 정확성을 확인할 수 있다.

<figure>
  <img src="/assets/images/2026-12-02-15-38-11.png" style="width:80% !important; height:auto;" alt="2026-12-02-15-38-11">
  <figcaption>2026-12-02-15-38-11</figcaption>
</figure>

### Step 2. Residual 함수 구현
```python
def range_residual(pose, landmark, measurement):

    dx = pose.x() - landmark[0]
    dy = pose.y() - landmark[1]

    predicted_range = np.sqrt(dx**2 + dy**2)

    residual = predicted_range - measurement

    return residual
```
이 함수는 다음 수식을 그대로 구현한다.
$$
r(\mathbf{x})=h(\mathbf{x},\mathbf{l})-z
$$

### Step 3. Analytical Jacobian 구현

```python
def range_jacobian(pose, landmark):

    dx = pose.x() - landmark[0]
    dy = pose.y() - landmark[1]

    d = np.sqrt(dx**2 + dy**2)

    if d < 1e-9:
        raise ValueError("Robot and landmark positions coincide.")

    theta = pose.theta()

    c = np.cos(theta)
    s = np.sin(theta)

    J = np.array([[
        (dx*c + dy*s) / d,
        (-dx*s + dy*c) / d,
        0.0
    ]])

    return J
```
Jacobian의 크기는 다음과 같다.
$$
J\in\mathbb R^{1\times3}
$$
Residual이 스칼라이므로 행이 하나이며, Pose2의 자유도가 3이므로 열이 세 개다.

## 2.4. 실습 2. Numerical Jacobian 검증

Custom Factor를 구현할 때 Jacobian 검증은 필수다.

Analytical Jacobian이 잘못되면 Optimizer가 잘못된 방향으로 업데이트하거나 수렴에 실패할 수 있다.

수치 미분은 다음 식을 이용한다.
$$
\frac{\partial r}{\partial\delta_i}
\approx
\frac{
r(T\operatorname{Exp}(h e_i))
-
r(T\operatorname{Exp}(-h e_i))
}{2h}
$$
GTSAM의 Pose2.retract()를 사용해 이를 구현한다.

### Step 1. Numerical Jacobian 함수

```python
def numerical_jacobian(pose, landmark, measurement, eps=1e-6):

    J = np.zeros((1, 3))

    for i in range(3):

        delta = np.zeros(3)
        delta[i] = eps

        pose_plus = pose.retract(delta)
        pose_minus = pose.retract(-delta)

        r_plus = range_residual(
            pose_plus, landmark, measurement
        )

        r_minus = range_residual(
            pose_minus, landmark, measurement
        )

        J[0, i] = (r_plus - r_minus) / (2 * eps)

    return J
```

### Step 2. Jacobian 비교

```python
J_analytic = range_jacobian(true_pose, landmark)

J_numeric = numerical_jacobian(
    true_pose,
    landmark,
    measured_range
)

print("Analytical Jacobian:")
print(J_analytic)

print("\nNumerical Jacobian:")
print(J_numeric)

print("\nDifference:")
print(J_analytic - J_numeric)

np.testing.assert_allclose(
    J_analytic,
    J_numeric,
    rtol=1e-5,
    atol=1e-7
)

print("\nJacobian verification passed.")
```
정상적으로 구현했다면 두 Jacobian은 수치 오차 범위 내에서 일치해야 한다.

<figure>
  <img src="/assets/images/2026-12-02-15-45-41.png" style="width:80% !important; height:auto;" alt="2026-12-02-15-45-41">
  <figcaption>2026-12-02-15-45-41</figcaption>
</figure>

### 실험 과제
로봇의 방향을 다음과 같이 변경하면서 비교한다.
```python
true_pose = gtsam.Pose2(2.0, 1.0, np.pi / 2)
```
확인할 사항은 다음과 같다.
- 로봇의 방향이 달라져도 예측 거리는 동일한가?
- Jacobian의 첫 번째, 두 번째 성분은 달라지는가?
- 세 번째 성분은 계속 0인가?
핵심: 거리 측정값 자체는 로봇의 방향과 무관하지만, 로컬 좌표계 기준의 위치 변화에 대한 Jacobian은 로봇의 방향에 영향을 받는다.

## 2.5. 실습 3. GTSAM CustomFactor 생성

이제 구현한 Residual과 Jacobian을 GTSAM Factor에 연결한다.

GTSAM Python의 CustomFactor는 다음 형태의 함수를 사용한다.

```python
def error_func(this, values, H):
    ...
    return residual
```
### Step 1. Custom Factor 정의

```python
def create_range_factor(
    pose_key,
    landmark,
    measurement,
    sigma
):

    noise = gtsam.noiseModel.Isotropic.Sigma(1, sigma)

    def error_func(this, values, H):

        pose = values.atPose2(pose_key)

        residual = range_residual(
            pose,
            landmark,
            measurement
        )

        if H is not None:

            H[0] = np.array(
                range_jacobian(pose, landmark),
                order="F"
            )

        return np.array([residual])

    factor = gtsam.CustomFactor(
        noise,
        [pose_key],
        error_func
    )

    return factor
```

이 함수는 다음 네 가지 요소를 하나의 Factor로 구성한다.

| 요소 | 역할 |
|---|---|
| `pose_key` | 최적화할 변수의 Key |
| `measurement` | 센서 측정값 |
| `sigma` | 측정 노이즈 |
| `error_func` | Residual 및 Jacobian 계산 |

여기서 error_func는 Raw Residual을 반환한다.

GTSAM은 Noise Model을 이용해 Residual과 Jacobian을 Whitening한다.

따라서 Residual 계산 함수에서 직접 sigma로 나누지 않는다.

## 2.6. 실습 4. Custom Factor를 이용한 Pose Optimization

이제 직접 만든 Custom Factor를 최적화에 사용한다.

단, 하나의 Landmark까지의 거리만으로는 2D Pose 전체를 결정할 수 없다.

하나의 거리 측정은 스칼라 제약 하나만 제공하기 때문이다.

따라서 이번 예제에서는 로봇의 초기 위치와 방향에 대한 Prior Factor를 함께 사용한다.

### Step 1. Factor Graph 생성

```python
graph = gtsam.NonlinearFactorGraph()

# Prior Noise
prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([0.5, 0.5, 0.2])
)

# Prior Factor
graph.add(
    gtsam.PriorFactorPose2(
        X(0),
        gtsam.Pose2(1.5, 0.5, 0.2),
        prior_noise
    )
)

# Custom Range Factor
range_factor = create_range_factor(
    X(0),
    landmark,
    measured_range,
    sigma
)

graph.add(range_factor)
```
여기서 Prior는 완전히 정확한 위치를 강제하는 것이 아니라, 불확실성을 가진 초기 위치 측정값으로 사용한다.

### Step 2. Initial Guess

```python
initial = gtsam.Values()

initial.insert(
    X(0),
    gtsam.Pose2(1.0, 0.0, 0.1)
)
```

### Step 3. Optimization

```python
optimizer = gtsam.LevenbergMarquardtOptimizer(
    graph,
    initial
)

result = optimizer.optimize()

print("Initial error:", graph.error(initial))
print("Final error:", graph.error(result))

print("\nInitial pose:")
print(initial.atPose2(X(0)))

print("\nOptimized pose:")
print(result.atPose2(X(0)))
```
실행 결과에서 다음을 확인한다.
$$
E(X_{\text{optimized}})
<
E(X_{\text{initial}})
$$
다만 최적화된 Pose가 반드시 Ground Truth와 일치하는 것은 아니다.

거리 측정과 Prior를 동시에 만족하는 절충된 결과가 나오기 때문이다.

<figure>
  <img src="/assets/images/2026-12-02-15-51-52.png" style="width:80% !important; height:auto;" alt="2026-12-02-15-51-52">
  <figcaption>2026-12-02-15-51-52</figcaption>
</figure>

## 2.7. 실습 5. Pose Graph에 Custom Factor 추가
이제 단일 Pose 최적화에서 실제 SLAM에 가까운 문제로 확장한다.

기존의 Odometry Factor와 Custom Range Factor를 함께 사용한다.

### 문제 구성
다음과 같은 로봇 궤적을 가정한다. 

<figure>
  <img src="/assets/images/2026-12-02-15-54-16.png" style="width:80% !important; height:auto;" alt="2026-12-02-15-54-16">
  <figcaption>2026-12-02-15-54-16</figcaption>
</figure>

로봇은 Odometry로 이동을 추정하고, 일부 위치에서 Landmark까지의 거리를 측정한다.

최적화 목적함수는 다음과 같다.
$$
E(X)=
E_{\text{prior}}
+
E_{\text{odom}}
+
E_{\text{range}}
$$
이는 서로 다른 측정 모델의 Factor를 하나의 Graph에 결합하는 예제다.

### Step 1. Ground Truth 생성

```python
true_poses = [
    gtsam.Pose2(0, 0, 0),
    gtsam.Pose2(2, 0, np.pi/2),
    gtsam.Pose2(2, 2, np.pi),
    gtsam.Pose2(0, 2, -np.pi/2)
]

landmark = np.array([4.0, 3.0])

rng = np.random.default_rng(42)
```
### Step 2. Graph 생성
```python
graph = gtsam.NonlinearFactorGraph()

prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([0.01, 0.01, 0.01])
)

odom_noise = gtsam.noiseModel.Diagonal.Sigmas(
    np.array([0.15, 0.15, 0.05])
)

range_sigma = 0.1

graph.add(
    gtsam.PriorFactorPose2(
        X(0),
        true_poses[0],
        prior_noise
    )
)

# Odometry Factors
for i in range(3):

    relative_pose = true_poses[i].between(
        true_poses[i+1]
    )

    graph.add(
        gtsam.BetweenFactorPose2(
            X(i),
            X(i+1),
            relative_pose,
            odom_noise
        )
    )

# Custom Range Factors
for i, pose in enumerate(true_poses):

    true_distance = np.linalg.norm(
        np.array([pose.x(), pose.y()]) - landmark
    )

    measured_distance = (
        true_distance + rng.normal(0, range_sigma)
    )

    graph.add(
        create_range_factor(
            X(i),
            landmark,
            measured_distance,
            range_sigma
        )
    )
```
여기서는 Custom Factor의 효과를 명확하게 확인하기 위해 Odometry 측정값에는 노이즈를 추가하지 않았다.

대신 Initial Guess와 Range Measurement에 오차를 포함한다.

실제 실험에서는 Odometry에도 노이즈를 추가하여 확장할 수 있다.

### Step 3. Initial Guess 생성

```python
initial = gtsam.Values()

initial_poses = [
    (0.2, -0.2, 0.1),
    (2.3, 0.3, 1.4),
    (2.4, 2.2, 3.0),
    (-0.3, 2.3, -1.4)
]

for i, (x, y, theta) in enumerate(initial_poses):

    initial.insert(
        X(i),
        gtsam.Pose2(x, y, theta)
    )
```
### Step 4. Optimization
```python
optimizer = gtsam.LevenbergMarquardtOptimizer(
    graph,
    initial
)

result = optimizer.optimize()

print("Initial error:", graph.error(initial))
print("Final error:", graph.error(result))
```

<figure>
  <img src="/assets/images/2026-12-02-16-03-54.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-03-54">
  <figcaption>2026-12-02-16-03-54</figcaption>
</figure>


### Step 5. 시각화
```python
import matplotlib.pyplot as plt

def extract_xy(values, n):
    return np.array([
        [
            values.atPose2(X(i)).x(),
            values.atPose2(X(i)).y()
        ]
        for i in range(n)
    ])

gt_xy = np.array([
    [p.x(), p.y()]
    for p in true_poses
])

initial_xy = extract_xy(initial, 4)
optimized_xy = extract_xy(result, 4)

plt.figure(figsize=(8, 7))

plt.plot(
    gt_xy[:, 0],
    gt_xy[:, 1],
    'go-',
    label="Ground Truth"
)

plt.plot(
    initial_xy[:, 0],
    initial_xy[:, 1],
    'r--o',
    label="Initial"
)

plt.plot(
    optimized_xy[:, 0],
    optimized_xy[:, 1],
    'b-o',
    label="Optimized"
)

plt.scatter(
    landmark[0],
    landmark[1],
    marker='*',
    s=200,
    color='black',
    label="Landmark"
)

plt.axis("equal")
plt.grid(True)
plt.legend()

plt.title("Pose Graph with Custom Range Factors")

plt.show()
```

<figure>
  <img src="/assets/images/2026-12-02-16-04-18.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-04-18">
  <figcaption>2026-12-02-16-04-18</figcaption>
</figure>

#### 결과 분석
다음 세 가지를 확인한다.
1. Initial Pose에 존재하던 오차가 줄어드는가?
2. Odometry Factor와 Range Factor가 함께 최적화에 기여하는가?
3. Range Measurement의 Noise Sigma를 변경하면 결과가 어떻게 달라지는가?
특히 이 실습에서 Custom Factor는 기존 Factor와 동일한 방식으로 Graph에 추가되고 최적화된다는 점이 중요하다.

## 2.8. 추가 실험 과제

핵심 구현을 완료했다면 다음 실험을 수행한다.

| 실험 | 변경 사항 | 분석 목표 |
|---|---|---|
| A | Range Sigma를 0.1 → 1.0으로 변경 | 측정값 가중치 영향 |
| B | Range Factor 제거 | Range 측정의 기여도 |
| C | Initial Guess를 더 부정확하게 변경 | 초기값 민감도 |
| D | Landmark 위치를 변경 | 측정 기하구조의 영향 |
| E | Jacobian을 전역 좌표 미분으로 변경 | 잘못된 Jacobian의 영향 |


### A. Range Sigma를 0.1 → 1.0으로 변경
오히려 결과가 좋아진다. 왜일까.
<figure>
  <img src="/assets/images/2026-12-02-16-25-12.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-25-12">
  <figcaption>2026-12-02-16-25-12</figcaption>
</figure>
<figure>
  <img src="/assets/images/2026-12-02-16-26-06.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-26-06">
  <figcaption>2026-12-02-16-26-06</figcaption>
</figure>

핵심은 측정값에 부여한 가중치가 실제 측정값의 정확도를 반영하지 못했기 때문이다.

현재 실습에서는 Range Measurement에 의도적으로 Bias를 추가했다.
$$
z_{\text{range}}=d_{\text{true}}+0.5+\epsilon
$$
따라서 Range Measurement는 실제 거리보다 평균적으로 0.5m 크게 측정된다.

그런데 Range Sigma를 0.1로 설정하면 Information Weight는 다음과 같다.
$$
\Omega_{\text{range}}=\frac{1}{0.1^2}=100
$$
이는 편향된 Range Measurement를 매우 강하게 신뢰한다는 의미다.

반면 Sigma를 1.0으로 설정하면
$$
\Omega_{\text{range}}=\frac{1}{1.0^2}=1
$$
이므로 편향된 측정값의 영향이 줄어든다.

결과적으로 Ground Truth에 더 가까운 Odometry와 Prior Factor가 최적화 결과를 더 강하게 결정하게 된다.

즉,
$$
\text{측정값의 가중치를 높이는 것}
\neq
\text{최적화 정확도가 높아지는 것}
$$
현재 Pose Graph에는 세 종류의 Factor가 존재한다.

Sigma와 정확도의 관계를 다음과 같이 정리할 수 있다. 

| Range Sigma | Range 가중치 | 예상 경향 |
|---|---:|---|
| 0.01 | 10,000 | Bias가 있는 Range에 과도하게 영향받음 |
| 0.1 | 100 | Range 측정값을 강하게 반영 |
| 0.5 | 4 | Range 영향 감소 |
| 1.0 | 1 | Odometry 영향 증가 |
| 10.0 | 0.01 | Range 영향이 거의 사라짐 |

현재 Odometry와 Prior가 상대적으로 정확하다면 Sigma를 증가시킬수록 Ground Truth와의 오차가 감소할 수 있다.

다만 Sigma를 무조건 크게 설정하는 것이 좋은 것은 아니다.

Odometry에 큰 Drift가 존재하고 Range Measurement가 정확하다면 반대 결과가 나타날 수 있다.

### B. Range Factor 제거
아래 코드를 주석처리 해봤다. 

```python
# Custom Range Factors
for i, pose in enumerate(true_poses):

    true_distance = np.linalg.norm(
        np.array([pose.x(), pose.y()]) - landmark
    )

    measured_distance = (
        true_distance + rng.normal(0, range_sigma)
    )

    graph.add(
        create_range_factor(
            X(i),
            landmark,
            measured_distance,
            range_sigma
        )
    )
```

<figure>
  <img src="/assets/images/2026-12-02-16-32-09.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-32-09">
  <figcaption>2026-12-02-16-32-09</figcaption>
</figure>

주석처리 하기 전의 Error값은 다음과 같았다. 
 - Initial error: 520.364532619741
 - Final error: 0.39730129282690524  

 주석처리 이후 에러값은 굉장히 많이 줄어든걸 알 수 있다. 

 - Initial error: 500.7246043941601
 - Final error: 8.221662587847138e-29

현재 실습에서는 Odometry 측정값을 Ground Truth에서 직접 생성했으므로, Range Factor를 제거하면 오히려 Ground Truth와 더 가까운 결과가 나타날 수 있다.

이는 Range 측정값에 노이즈나 Bias가 존재하기 때문이다.  

핵심: Factor를 추가한다고 항상 추정 정확도가 높아지는 것은 아니다. 측정값의 정확성과 Noise Model의 적절성이 중요하다.


### C. Initial Guess를 더 부정확하게 변경
기존의 Initial Guess 는 다음과 같았다. 
```python
initial_poses = [
    (0.2, -0.2, 0.1),
    (2.3, 0.3, 1.4),
    (2.4, 2.2, 3.0),
    (-0.3, 2.3, -1.4)
]
```
이걸 좀 많이 비틀어보자. 

```python
initial_poses = [
    (1.5, -2.0, 1.0),
    (5.0, -2.0, -1.0),
    (-1.0, 5.0, 0.5),
    (3.0, -3.0, 2.5)
]
```
실험해보면 다음과 같다. 

변경 전의 Error값은 다음과 같았다. 
 - Initial error: 520.364532619741
 - Final error: 0.39730129282690524  

변경후는 다음과 같다. 
 - Initial error: 46376.24839788403
 - Final error: 0.3973012926877046

 잘 찾는다. 

 <figure>
  <img src="/assets/images/2026-12-02-16-40-15.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-40-15">
  <figcaption>2026-12-02-16-40-15</figcaption>
</figure>

Graph SLAM 이 initial Guess에 대해 얼마나 강한가를 알 수 있는 부분이다. 


### D. Landmark 위치를 변경

랜드마크는 아래 코드에서 좌표를 정하고 있다. 

```python
true_poses = [
    gtsam.Pose2(0, 0, 0),
    gtsam.Pose2(2, 0, np.pi/2),
    gtsam.Pose2(2, 2, np.pi),
    gtsam.Pose2(0, 2, -np.pi/2)
]

landmark = np.array([4.0, 3.0]) # 요기. 

rng = np.random.default_rng(42)
```

이제 이 값을 바꿔보자. 

| Case | Landmark 위치 | 특징 |
|---|---|---|
| A | (4.0, 3.0) | 기존 위치 |
| B | (1.0, 1.0) | 로봇 경로 내부 |
| C | (10.0, 10.0) | 로봇에서 멀리 떨어진 위치 |
| D | (1.0, -5.0) | 로봇 경로의 아래쪽 |

A. (4.0, 3.0) Base Line
- Initial error: 520.364532619741
- Final error: 0.39730129282690524
 

B. (1.0, 1.0)

- Initial error: 513.8478378891378
- Final error: 0.25954411465821564

<figure>
  <img src="/assets/images/2026-12-02-16-48-52.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-48-52">
  <figcaption>2026-12-02-16-48-52</figcaption>
</figure>

C. (10.0, 10.0)
- Initial error: 518.3065695361447
- Final error: 0.4600021718696594

<figure>
  <img src="/assets/images/2026-12-02-16-51-52.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-51-52">
  <figcaption>2026-12-02-16-51-52</figcaption>
</figure>

D. (1.0, -5.0)
- Initial error: 519.7657497780077
- Final error: 0.5061405552801728
<figure>
  <img src="/assets/images/2026-12-02-16-52-58.png" style="width:80% !important; height:auto;" alt="2026-12-02-16-52-58">
  <figcaption>2026-12-02-16-52-58</figcaption>
</figure>

결과값에선 크게 차이가 없지만, 중간에 있는 Jacobian을 유심히 봐야 한다. 

예를 들어 로봇이 $(0,0)$에 있을 때 다음과 같은 차이가 발생한다.  

Case A. Landmark = (4, 3)
$$
J_{\text{global}}=
\begin{bmatrix}
-0.8 & -0.6
\end{bmatrix}
$$
Case B. Landmark = (1, 0)
$$
J_{\text{global}}=
\begin{bmatrix}
-1 & 0
\end{bmatrix}
$$
Case B에서는 작은 위치 변화에 대해 x 방향 오차만 1차적으로 관측된다.  

즉, 해당 Range Factor 하나만으로는 y 방향 위치 변화를 충분히 제약할 수 없다.

여러 위치에서 측정하거나 다른 Factor를 결합하면 이러한 한계를 보완할 수 있다.

### E. Jacobian을 전역 좌표 미분으로 변경
GTSAM의 Pose2에서 전역 좌표 기준 Jacobian을 사용했을 때 발생하는 문제를 분석한다.

이번 실험에서는 다음 세 가지를 비교한다.
1. Analytical Jacobian (Local Coordinates) — 정상 구현
2. Analytical Jacobian (Global Coordinates) — 잘못된 구현
3. Numerical Jacobian — 정답 검증용
특히 Jacobian이 잘못되어도 Optimizer가 수렴할 수 있는지, 그리고 최적화 결과에 어떤 영향을 미치는지 확인한다.

#### 1. 이론: Global Jacobian vs Local Jacobian
Range Measurement의 Residual은 다음과 같다.
$$
r(x,y,\theta)=
\sqrt{(x-l_x)^2+(y-l_y)^2}-z
$$
전역 좌표에 대한 Jacobian은 다음과 같다.
$$
\boxed{
J_{\text{global}}=
\begin{bmatrix}
\frac{d_x}{d} &
\frac{d_y}{d} &
0
\end{bmatrix}
}
$$
여기서
$$
d_x=x-l_x,\qquad d_y=y-l_y
$$
$$
d=\sqrt{d_x^2+d_y^2}
$$
이다.

반면 GTSAM의 Pose2는 Local Coordinates를 기반으로 상태를 업데이트한다.
$$
T_{\text{new}}=T\operatorname{Exp}(\delta)
$$
따라서 올바른 Jacobian은 다음과 같다.
$$
\boxed{
J_{\text{local}}=
\begin{bmatrix}
\frac{d_x\cos\theta+d_y\sin\theta}{d} &
\frac{-d_x\sin\theta+d_y\cos\theta}{d} &
0
\end{bmatrix}
}
$$
로봇의 방향이 $\theta=0$이면 두 Jacobian이 일치한다.

하지만 $\theta\neq0$이면 일반적으로 서로 다르다.

#### 2. Step 1 — 잘못된 Jacobian 구현
기존 range_jacobian() 함수를 수정하지 않고 새로운 함수를 추가한다.

```python
def range_jacobian_wrong(pose, landmark):

    dx = pose.x() - landmark[0]
    dy = pose.y() - landmark[1]

    d = np.sqrt(dx**2 + dy**2)

    if d < 1e-9:
        raise ValueError("Robot and landmark coincide.")

    # Global-coordinate Jacobian
    J = np.array([[
        dx / d,
        dy / d,
        0.0
    ]])

    return J
```

이 함수의 수식 자체는 전역 좌표 미분으로서 정확하다.

문제는 GTSAM Optimizer가 기대하는 Local Coordinates 기준의 Jacobian과 다르다는 점이다.

#### 3. Step 2 — Analytical Jacobian 비교

먼저 최적화를 수행하기 전에 Jacobian 자체를 비교한다.

다음 코드를 Jacobian 선언한 곳 뒤에서 실행해보자. 

```python
pose = gtsam.Pose2(
    2.0,
    1.0,
    np.pi / 2
)

landmark = np.array([5.0, 3.0])

measurement = 3.6

J_local = range_jacobian(
    pose,
    landmark
)

J_global = range_jacobian_wrong(
    pose,
    landmark
)

J_numeric = numerical_jacobian(
    pose,
    landmark,
    measurement
)

print("Correct Local Jacobian:")
print(J_local)

print("\nWrong Global Jacobian:")
print(J_global)

print("\nNumerical Jacobian:")
print(J_numeric)
```



<figure>
  <img src="/assets/images/2026-12-02-17-00-04.png" style="width:80% !important; height:auto;" alt="2026-12-02-17-00-04">
  <figcaption>2026-12-02-17-00-04</figcaption>
</figure>

Numerical Jacobian은 Local Jacobian과 일치하지만, 의도적으로 잘못선언한 Jacobian은 오차가 있다. 

#### 3. Step 3 — Custom Factor에서 Jacobian 선택
기존 create_range_factor()를 수정하여 올바른 Jacobian과 잘못된 Jacobian을 선택할 수 있도록 한다.

```python
def create_range_factor(
    pose_key,
    landmark,
    measurement,
    sigma,
    use_wrong_jacobian=False
):

    noise = gtsam.noiseModel.Isotropic.Sigma(
        1,
        sigma
    )

    def error_func(this, values, H):

        pose = values.atPose2(pose_key)

        residual = range_residual(
            pose,
            landmark,
            measurement
        )

        if H is not None:

            if use_wrong_jacobian:
                J = range_jacobian_wrong(
                    pose,
                    landmark
                )
            else:
                J = range_jacobian(
                    pose,
                    landmark
                )

            H[0] = np.array(
                J,
                order="F"
            )

        return np.array([residual])

    return gtsam.CustomFactor(
        noise,
        [pose_key],
        error_func
    )
```
이제 동일한 Range Factor를 두 가지 설정으로 생성할 수 있다.

Factor를 만드는 곳에 다음 코드를 붙여넣자. 

```python
# Correct Jacobian
factor_correct = create_range_factor(
    X(0),
    landmark,
    measurement,
    sigma=0.1,
    use_wrong_jacobian=False
)

# Wrong Jacobian
factor_wrong = create_range_factor(
    X(0),
    landmark,
    measurement,
    sigma=0.1,
    use_wrong_jacobian=True
)
```

#### 4. Step 4 — 동일한 Pose Graph에서 결과 비교
두 Optimizer가 같은 문제를 풀도록 Graph 생성 함수를 정의한다.

Measurement, Noise Model, Initial Guess는 동일하게 유지한다.  
Jacobian 구현만 변경한다.

```python
rng = np.random.default_rng(42)

landmark = np.array([4.0, 3.0])

range_sigma = 0.1

range_measurements = []

for pose in true_poses:

    true_distance = np.linalg.norm(
        np.array([pose.x(), pose.y()]) - landmark
    )

    measured_distance = (
        true_distance
        + rng.normal(0, range_sigma)
    )

    range_measurements.append(measured_distance)
```

```python
def build_graph(use_wrong_jacobian=False):

    graph = gtsam.NonlinearFactorGraph()

    # Prior
    graph.add(
        gtsam.PriorFactorPose2(
            X(0),
            true_poses[0],
            prior_noise
        )
    )

    # Odometry
    for i in range(len(true_poses) - 1):

        relative_pose = true_poses[i].between(
            true_poses[i + 1]
        )

        graph.add(
            gtsam.BetweenFactorPose2(
                X(i),
                X(i + 1),
                relative_pose,
                odom_noise
            )
        )

    # Range
    for i in range(len(true_poses)):

        graph.add(
            create_range_factor(
                X(i),
                landmark,
                range_measurements[i],
                range_sigma,
                use_wrong_jacobian=use_wrong_jacobian
            )
        )

    return graph
```
```python
graph_correct = build_graph(
    use_wrong_jacobian=False
)

graph_wrong = build_graph(
    use_wrong_jacobian=True
)

optimizer_correct = gtsam.LevenbergMarquardtOptimizer(
    graph_correct,
    initial
)

optimizer_wrong = gtsam.LevenbergMarquardtOptimizer(
    graph_wrong,
    initial
)

result_correct = optimizer_correct.optimize()
result_wrong = optimizer_wrong.optimize()

print("Correct Jacobian:")
print("Final Error:", graph_correct.error(result_correct))

print("\nWrong Jacobian:")
print("Final Error:", graph_wrong.error(result_wrong))

```


결과

<figure>
  <img src="/assets/images/2026-12-02-17-08-19.png" style="width:80% !important; height:auto;" alt="2026-12-02-17-08-19">
  <figcaption>2026-12-02-17-08-19</figcaption>
</figure>

잘못된 Jacobian을 사용하는 경우 수렴이 느려지거나 다른 결과에 도달할 수 있다.

그러나 현재 Pose Graph는 Prior와 Odometry 제약이 강하기 때문에 두 결과가 비슷하게 나타날 가능성도 있다.

또한 LM은 Damping을 사용하므로 Jacobian이 일부 잘못되어도 정상적으로 수렴하는 것처럼 보일 수 있다.

시각화 해보면 다음과 같다. 

<figure>
  <img src="/assets/images/2026-12-02-17-08-51.png" style="width:80% !important; height:auto;" alt="2026-12-02-17-08-51">
  <figcaption>2026-12-02-17-08-51</figcaption>
</figure>

```python
correct_xy = extract_xy(
    result_correct,
    len(true_poses)
)

wrong_xy = extract_xy(
    result_wrong,
    len(true_poses)
)

gt_xy = np.array([
    [p.x(), p.y()]
    for p in true_poses
])

plt.figure(figsize=(9, 8))

plt.plot(
    gt_xy[:, 0],
    gt_xy[:, 1],
    'k--o',
    label="Ground Truth"
)

plt.plot(
    correct_xy[:, 0],
    correct_xy[:, 1],
    'b-o',
    label="Correct Jacobian"
)

plt.plot(
    wrong_xy[:, 0],
    wrong_xy[:, 1],
    'r--x',
    label="Wrong Jacobian"
)

plt.axis("equal")
plt.grid(True)
plt.legend()
plt.title("Effect of Incorrect Jacobian")

plt.show()
```



## 마무리

Part 2의 핵심 결론
$$
\boxed{
\text{올바른 Residual}
+
\text{잘못된 Jacobian}
\Rightarrow
\text{부정확한 선형화}
}
$$
따라서 Custom Factor를 구현할 때는 반드시 Numerical Jacobian 검증을 수행해야 한다.

최종 최적화 결과가 정상적으로 보인다는 이유만으로 Jacobian이 정확하다고 판단해서는 안 된다.