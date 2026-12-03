"""Per-step masking vs the global conditional on a 2-step decoding tree.

Edge thickness and leaf labels morph from what masked decoding samples (A x = 0.70) to the
true conditional P(y | valid) (A x = 0.19): the trap prefix A shrinks, branch B grows.
"""
from manim import *
import numpy as np

BG = "#0f1117"

# Masked decoding vs global conditional (from part 6 of strict_json_dumber.py)
ROOT_EDGE = {"A": (0.70, 0.07 / 0.37), "B": (0.30, 0.30 / 0.37)}
LEAF = {  # (masked, global conditional)
    ("A", "x"): (0.70, 0.07 / 0.37),
    ("B", "x"): (0.09, 0.09 / 0.37),
    ("B", "y"): (0.09, 0.09 / 0.37),
    ("B", "z"): (0.12, 0.12 / 0.37),
}
CHILD_EDGE = {("A", "x"): 1.0, ("B", "x"): 0.3, ("B", "y"): 0.3, ("B", "z"): 0.4}


class LocalVsGlobalTree(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG
        m = ValueTracker(0.0)

        def lerp(pair: tuple[float, float]) -> float:
            return (1 - m.get_value()) * pair[0] + m.get_value() * pair[1]

        root = np.array([-5.4, -0.5, 0])
        mid = {"A": np.array([-1.9, 1.15, 0]), "B": np.array([-1.9, -1.9, 0])}
        leaf_pos = {("A", "x"): np.array([1.6, 1.9, 0]), ("A", "y"): np.array([1.6, 0.6, 0]),
                    ("B", "x"): np.array([1.6, -0.9, 0]), ("B", "y"): np.array([1.6, -2.0, 0]),
                    ("B", "z"): np.array([1.6, -3.1, 0])}

        def width(w: float) -> float:
            return 1.5 + 16 * w

        root_dot = Dot(root, radius=0.1, color=WHITE)
        root_edges = VGroup(*[
            always_redraw(lambda a=a: Line(root, mid[a], stroke_color=YELLOW if a == "A" else TEAL,
                                           stroke_width=width(lerp(ROOT_EDGE[a]))))
            for a in ("A", "B")])
        child_edges = VGroup(*[
            Line(mid[s[0]], leaf_pos[s], stroke_color=YELLOW if s[0] == "A" else TEAL,
                 stroke_width=width(0.45 * CHILD_EDGE[s]))
            for s in LEAF])
        invalid_edge = DashedLine(mid["A"], leaf_pos[("A", "y")], stroke_color=RED, stroke_width=3)
        cross = Cross(scale_factor=0.18, stroke_color=RED).move_to(leaf_pos[("A", "y")])

        mid_lbls = VGroup(*[Text(a, font_size=30).next_to(mid[a], UP, buff=0.2) for a in ("A", "B")])
        mid_dots = VGroup(*[Dot(mid[a], radius=0.09) for a in ("A", "B")])
        edge_lbls = VGroup(
            MathTex(r"0.9", font_size=26, color=RED).next_to(invalid_edge.get_center(), DOWN, buff=0.12),
            MathTex(r"0.1", font_size=26, color=GREEN).next_to(child_edges[0].get_center(), UP, buff=0.12),
        )

        leaf_groups = VGroup()
        for s in list(LEAF) + [("A", "y")]:
            dot = Dot(leaf_pos[s], radius=0.09, color=GREEN if s in LEAF else RED)
            name = Text(" ".join(s), font_size=28, color=GREEN if s in LEAF else RED)
            name.next_to(dot, RIGHT, buff=0.2)
            leaf_groups.add(dot, name)
            if s in LEAF:
                num = DecimalNumber(lerp(LEAF[s]), num_decimal_places=2, font_size=32,
                                    color=YELLOW if s == ("A", "x") else WHITE)
                num.next_to(name, RIGHT, buff=0.35)
                num.add_updater(lambda d, s=s: d.set_value(lerp(LEAF[s])))
                leaf_groups.add(num)
            else:
                leaf_groups.add(Text("invalid", font_size=24, color=RED).next_to(name, RIGHT, buff=0.35))

        ratio = always_redraw(lambda: MathTex(r"3.70\times", font_size=34, color=YELLOW)
                              .next_to(leaf_pos[("A", "x")], RIGHT, buff=2.25)
                              .set_opacity(max(0.0, 1 - 2.5 * m.get_value())))

        eq_masked = MathTex(r"P_{\text{masked}}(y) = \prod_t \frac{p(y_t \mid y_{<t})}{M_t}", font_size=36)
        eq_global = MathTex(r"P(y \mid \text{valid}) = \frac{P(y)}{Z}", font_size=36)
        eq_masked.to_corner(UL, buff=0.4)
        eq_global.to_corner(UR, buff=0.4)
        tag_masked = Text("what masking samples", font_size=22).next_to(eq_masked, DOWN, buff=0.12)
        tag_global = Text("what we want", font_size=22).next_to(eq_global, DOWN, buff=0.12)
        left = VGroup(eq_masked, tag_masked)
        right = VGroup(eq_global, tag_global)
        left.add_updater(lambda g: g.set_opacity(1 - 0.7 * m.get_value()))
        right.add_updater(lambda g: g.set_opacity(0.3 + 0.7 * m.get_value()))
        left.update(); right.update()  # apply opacities on frame 0 so the loop seam matches

        self.add(root_edges, child_edges, invalid_edge, cross, root_dot, mid_dots, mid_lbls,
                 edge_lbls, leaf_groups, ratio, left, right)
        self.wait(0.8)
        self.play(m.animate.set_value(1.0), run_time=4, rate_func=smooth)
        self.wait(1.2)
        self.play(m.animate.set_value(0.0), run_time=3, rate_func=smooth)
        self.wait(0.6)
