# AGENTS.md - AI 에이전트 가이드

이 문서는 AI 코딩 에이전트(GitHub Copilot, Claude 등)가 MDG 프로젝트에서 작업할 때 따라야 할 지침을 정의합니다.

---

## 프로젝트 개요

**Memorial Decision Graph (MDG)**는 계산 정신의학 연구 및 교육을 위한 Python 라이브러리입니다.

- **목적**: 인간의 사고와 의사결정 과정을 방향 그래프로 모델링
- **대상**: 연구자, 교육자 (임상 사용 불가)
- **핵심 개념**: ThoughtNode, LatentNode, DecisionEdge, Psychiatric Phenotypes

> ⚠️ **중요**: 이 라이브러리는 교육 및 연구 목적으로만 사용됩니다. 임상 진단이나 치료 결정에 사용해서는 안 됩니다.

---

## 개발 환경 설정

### 패키지 매니저: UV

이 프로젝트는 **[UV](https://docs.astral.sh/uv/)**를 패키지 매니저로 사용합니다. pip 대신 UV 명령어를 사용하세요.

### 환경 설정

```bash
# 개발 의존성 포함 동기화
uv sync --dev

# 모든 선택적 의존성 포함 동기화
uv sync --all-extras
```

### 의존성 관리

```bash
# 패키지 추가
uv add <package-name>

# 개발 의존성 추가
uv add --dev <package-name>

# 선택적 의존성 그룹에 추가
uv add --optional torch <package-name>

# 패키지 제거
uv remove <package-name>

# 잠금 파일 업데이트
uv lock
```

---

## UV 명령어 가이드

### 자주 사용하는 명령어

| 작업 | 명령어 |
|------|--------|
| 의존성 동기화 | `uv sync` |
| 테스트 실행 | `uv run pytest` |
| 타입 체크 | `uv run mypy src/` |
| 린트 | `uv run ruff check src/ tests/` |
| 포맷팅 | `uv run ruff format src/ tests/` |
| 특정 스크립트 실행 | `uv run python <script.py>` |
| 패키지 설치 상태 확인 | `uv pip list` |

### 테스트

```bash
# 전체 테스트 실행
uv run pytest

# 커버리지 포함 테스트
uv run pytest --cov=src/mdg --cov-report=term-missing

# 특정 테스트 파일 실행
uv run pytest tests/test_core.py

# 특정 테스트 함수 실행
uv run pytest tests/test_core.py::test_thought_node_creation -v
```

### 코드 품질

```bash
# 린트 검사
uv run ruff check src/ tests/

# 린트 자동 수정
uv run ruff check --fix src/ tests/

# 코드 포맷팅
uv run ruff format src/ tests/

# 타입 검사
uv run mypy src/
```

---

## 프로젝트 구조

```
mdg/
├── pyproject.toml          # 프로젝트 설정 (UV 관리)
├── uv.lock                 # 의존성 잠금 파일 (커밋 필요)
├── src/
│   └── mdg/
│       ├── __init__.py     # 패키지 진입점
│       ├── py.typed        # PEP 561 타입 마커
│       └── core/           # 핵심 데이터 구조
│           ├── nodes.py    # ThoughtNode, LatentNode
│           ├── edges.py    # DecisionEdge
│           ├── graph.py    # MemorialDecisionGraph
│           ├── trajectory.py
│           └── parameters.py
├── tests/                  # 테스트 스위트
├── docs/                   # 문서
│   ├── THEORY.md          # 이론적 배경
│   └── ARCHITECTURE.md    # 아키텍처 설계
└── examples/              # 예제 스크립트 (향후)
```

---

## 코딩 스타일 가이드

### Python 버전

- **최소 버전**: Python 3.10
- **타겟 버전**: Python 3.10, 3.11, 3.12

### 타입 힌팅

모든 함수와 클래스에 타입 힌트를 사용합니다:

```python
from typing import Any

def compute_q_value(
    reward: float,
    discount_factor: float,
    next_value: float,
) -> float:
    """Q-value 계산."""
    return reward + discount_factor * next_value
```

### Docstring 스타일

Google 스타일 docstring을 사용합니다:

```python
def add_thought(
    self,
    features: ArrayLike,
    metadata: dict[str, Any] | None = None,
) -> ThoughtNode:
    """ThoughtNode를 그래프에 추가합니다.

    Args:
        features: 상태를 인코딩하는 특성 벡터.
        metadata: 추가 메타데이터 (선택사항).

    Returns:
        생성된 ThoughtNode.

    Raises:
        ValueError: features가 비어있는 경우.
    """
```

### 네이밍 컨벤션

- **클래스**: PascalCase (`ThoughtNode`, `DecisionEdge`)
- **함수/메서드**: snake_case (`compute_transition_probs`)
- **상수**: UPPER_SNAKE_CASE (`DEFAULT_DISCOUNT_FACTOR`)
- **프라이빗**: 언더스코어 접두사 (`_internal_method`)

### Import 순서

```python
# 1. 표준 라이브러리
from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

# 2. 서드파티 라이브러리
import networkx as nx
import numpy as np
from numpy.typing import ArrayLike

# 3. 로컬 모듈
from mdg.core.nodes import ThoughtNode
from mdg.core.parameters import TransitionParameters
```

---

## 주요 설계 원칙

### 1. 상속보다 조합 (Composition over Inheritance)

`MemorialDecisionGraph`는 NetworkX `DiGraph`를 내부적으로 조합 방식으로 사용합니다:

```python
class MemorialDecisionGraph:
    def __init__(self) -> None:
        self._graph = nx.DiGraph()  # 내부 구현
```

### 2. 지연 계산 (Lazy Computation)

전이 확률과 Q-값은 저장하지 않고 필요할 때 계산합니다:

```python
def compute_transition_probs(self, node_id: str) -> dict[str, float]:
    """전이 확률을 동적으로 계산."""
    q_values = self.compute_q_values(node_id)
    # softmax 적용
    ...
```

### 3. 불변 노드 특성 (Immutable Node Features)

노드의 특성 벡터는 생성 후 변경하지 않습니다. 상태 변경은 새 노드를 생성합니다.

### 4. Strict 타입 검사

`mypy --strict` 설정을 사용합니다. 모든 함수에 타입 힌트가 필요합니다.

---

## 테스트 작성 지침

### 테스트 파일 위치

- 테스트 파일: `tests/test_<module>.py`
- Fixtures: `tests/conftest.py`

### 테스트 명명

```python
def test_thought_node_creation_with_valid_features() -> None:
    """유효한 특성으로 ThoughtNode 생성 테스트."""

def test_edge_raises_error_on_invalid_probability() -> None:
    """잘못된 확률에서 에러 발생 테스트."""
```

### Fixture 사용

```python
import pytest
from mdg import MemorialDecisionGraph, ThoughtNode

@pytest.fixture
def sample_graph() -> MemorialDecisionGraph:
    """테스트용 샘플 그래프 생성."""
    graph = MemorialDecisionGraph()
    # 노드와 엣지 추가
    return graph
```

---

## 작업 시 주의사항

### DO (해야 할 것)

- ✅ 모든 변경사항에 대해 `uv run pytest` 실행
- ✅ 새 기능 추가 시 테스트 작성
- ✅ 타입 힌트 사용
- ✅ docstring 작성
- ✅ `uv run ruff check` 및 `uv run mypy` 통과 확인

### DON'T (하지 말아야 할 것)

- ❌ `pip install` 사용 (대신 `uv add` 사용)
- ❌ `python` 직접 호출 (대신 `uv run python` 사용)
- ❌ `uv.lock` 파일 수동 편집
- ❌ 타입 힌트 없는 함수 작성
- ❌ 임상 진단/치료 관련 기능 구현

---

## 선택적 의존성

프로젝트는 다양한 백엔드와 기능을 지원합니다:

```bash
# PyTorch 백엔드
uv sync --extra torch

# JAX 백엔드
uv sync --extra jax

# 시각화
uv sync --extra viz

# 문서 생성
uv sync --extra docs

# 모든 선택적 의존성
uv sync --all-extras
```

---

## 관련 문서

- [README.md](README.md) - 프로젝트 개요 및 빠른 시작
- [docs/THEORY.md](docs/THEORY.md) - 이론적 배경
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - 아키텍처 설계

---

## 버전 정보

- **Python**: >=3.10
- **UV**: 최신 버전 권장
- **MDG**: 0.1.0

---

*마지막 업데이트: 2025-11-30*
