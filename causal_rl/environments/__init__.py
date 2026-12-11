from .causal_env import CausalEnv, ConstantEnv, TrivialEnv
from .dense_env import Torus
from .mujoco import Mujoco
from .multi_typed import MultiTyped, WithTypes
from .nri_envs import DenseEnv, HardSpheres

env_map = {
    "constant": ConstantEnv,
    "trivial": TrivialEnv,
    "dense": DenseEnv,
    "hard_spheres": HardSpheres,
}
