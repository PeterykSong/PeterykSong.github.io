---
#order: 70
layout: single

title: "DH 파라미터"
date: 2026-03-24 00:00:00 +0900
#last_modified_at: 2021-11-15 14:39:23 +0900
related: false
is_post: True
topic: hardware

tags:
  - Robotics
  - Kinematics
  - DH Parameter
  - Hardware
  
---

매번 헷갈려. 
{: .notice}

# Kinematics  
 로봇을 공부하게 되면 제일 먼저 배우게 되는게 로봇 기구학이다.   
 특히 Open-link 메커니즘에 대해 배우게 되는데, 이때 가장 흔하게 쓰이는게 DH 파라미터를 이용한 표현이다.   

<figure>
  <img src="/assets/images/2026-11-30-21-53-05.png" style="width:80% !important; height:auto;" alt="2026-11-30-21-53-05">
  <figcaption>2026-11-30-21-53-05</figcaption>
</figure>

문제는 매번 배우고, 연습문제를 풀어봐도 헷갈리고 틀린다는것이다. 

# 지수표현
DH 파라미터는 기구 설계자들의 입장에서 유리한 표현방법이고,   
제어/프로그래밍 하는 입장에서는 지수승으로 표현하는게 유리할때가 많다.    

이는 Calibration이나 시스템의 거동등에 대한 해석을 할때 이미 행렬형태로 정의가 되어있는 데이터들이므로 계산이 쉽기 때문이다.  

<figure>
  <img src="/assets/images/2026-11-30-22-09-08.png" style="width:80% !important; height:auto;" alt="2026-11-30-22-09-08">
  <figcaption>2026-11-30-22-09-08</figcaption>
</figure>



# Visualization

문제는 근 15년을 넘게. 아직도 문제 풀때면 헷갈려 죽겠다는거다. 
이게 이거 맞는가 싶어 몇번을 풀어보아도 이게 정답인지 알수가 없어서, 시험만 보면 족족 틀리기 때문이다. 

문제에 대한 답을 좀 시각화해서 보여주면 좋을텐데. 세상에 3D 캐드가 나온 시절이 언제인데 이거 아직도 시뮬레이터처럼 보여주는게 없는가 싶었다.   

그래서 분명히 누군가가 이걸 풀었을것이라 생각하고 열심히 찾아봤는데, 매트랩으로 만들어진건 제법 있더라만 파이썬으로 만들어진건 잘 안보였고.  
심지어 만들어진 매트랩코드도 이상하게 돌아가지 않더라.  

그래서, 최근 바이브코딩 실습 차원에서 클로드에 부탁해 만들었다. 

표현은 three.js 를 사용하여 웹상에서도 3D그래픽으로  표현할 수 있도록 꾸며봤다. 

<iframe src="{{ '/assets/dh-screw-viewer/' | relative_url }}"
        title="DH 나사축 뷰어" loading="lazy"
        style="width:100%; height:800px; border:1px solid #ccc;"></iframe>

지금도 이걸 손으로 풀려고 도전하는 친구들에게 작은 도움이 될 수 있기를. 



    
