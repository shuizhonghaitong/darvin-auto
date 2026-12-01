"""Regression coverage for the target-architecture OCR build assertion."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


PERCEPTION = Path(__file__).resolve().parents[1]
ASSERT_SCRIPT = PERCEPTION / "tools" / "ocr_build_assert.py"


def _load_assert_module():
    spec = importlib.util.spec_from_file_location(
        "ocr_build_assert_under_test", ASSERT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bootstrap_adds_dist_and_site_packages(monkeypatch, tmp_path):
    module = _load_assert_module()
    dist = (tmp_path / "opt" / "ros" / "humble" / "local" / "lib"
            / "python3.8" / "dist-packages")
    site = (tmp_path / "ros_ws" / "install" / "demo" / "lib"
            / "python3.10" / "site-packages")
    dist.mkdir(parents=True)
    site.mkdir(parents=True)
    monkeypatch.setattr(sys, "path", list(sys.path))

    discovered = module._bootstrap_ros_python_paths(patterns=[str(dist), str(site)])

    assert set(discovered) == {str(dist), str(site)}
    assert str(dist) in sys.path
    assert str(site) in sys.path


def test_bootstrap_makes_rclpy_importable_from_a_ros_layout(monkeypatch, tmp_path):
    """No real rclpy is installed on the build host; the ROS tree must supply it."""
    module = _load_assert_module()
    dist = (tmp_path / "opt" / "ros" / "humble" / "local" / "lib"
            / "python3.8" / "dist-packages")
    dist.mkdir(parents=True)
    (dist / "rclpy.py").write_text("BOOTSTRAPPED_FROM_ROS_TREE = True\n",
                                   encoding="utf-8")

    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in list(sys.modules):
        if name == "rclpy" or name.startswith("rclpy."):
            monkeypatch.delitem(sys.modules, name)

    discovered = module._bootstrap_ros_python_paths(patterns=[str(dist)])
    import rclpy

    assert discovered == (str(dist),)
    assert rclpy.BOOTSTRAPPED_FROM_ROS_TREE is True


def test_bootstrap_with_no_matching_paths_is_a_noop(monkeypatch, tmp_path):
    module = _load_assert_module()
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = list(sys.path)

    discovered = module._bootstrap_ros_python_paths(
        patterns=[str(tmp_path / "does-not-exist")], python_path="")

    assert discovered == ()
    assert sys.path == before


def test_dockerfile_step_59_sources_ros_before_the_assertion():
    text = (PERCEPTION / "Dockerfile.jetson").read_text(encoding="utf-8")
    step = text.split("COPY perception/tools/ocr_build_assert.py", 1)[1]
    step = step.split("CMD [", 1)[0]

    assert "bash -lc 'set -e;" in step
    for setup in (
        "/opt/ros/humble/setup.bash",
        "/opt/ros/humble/install/setup.bash",
        "/ros_ws/install/setup.bash",
    ):
        assert setup in step
    assert '. "$setup"' in step
    assert "import rclpy" in step
    assert "the assertion will bootstrap ROS paths" in step
    assert step.index("import rclpy") < step.index("timeout 900 python3")


def test_dockerfile_pth_layer_includes_both_ros_layouts():
    text = (PERCEPTION / "Dockerfile.jetson").read_text(encoding="utf-8")
    pth_layer = text.split(
        'print(sysconfig.get_path("purelib"))', 1)[1]
    pth_layer = pth_layer.split("# ROS2 shared libraries", 1)[0]

    assert '-name "site-packages" -o -name "dist-packages"' in pth_layer
    assert "/ros_ws/install" in pth_layer
    assert "find /opt/ros/humble " in pth_layer
    assert 'test -s "${PTH}"' in pth_layer
