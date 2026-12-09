import Lean

namespace SupervisedExecution

def Agree {α : Type} (positions : List Nat) (x y : Nat → α) : Prop :=
  ∀ p ∈ positions, x p = y p

structure Stage (α : Type) where
  eval : (Nat → α) → Nat → α
  reads : Nat → List Nat
  respects : ∀ p x y, Agree (reads p) x y → eval x p = eval y p

def required {α : Type} : List (Stage α) → List Nat → List Nat
  | [], out => out
  | layer :: later, out => (required later out).flatMap layer.reads

def evaluate {α : Type} : List (Stage α) → (Nat → α) → Nat → α
  | [], inputs => inputs
  | layer :: later, inputs => evaluate later (layer.eval inputs)

theorem one_stage {α : Type} (layer : Stage α) (out : List Nat) (x y : Nat → α)
    (same : Agree (out.flatMap layer.reads) x y) :
    Agree out (layer.eval x) (layer.eval y) := by
  intro p hp
  apply layer.respects
  intro q hq
  apply same q
  exact List.mem_flatMap.mpr ⟨p, hp, hq⟩

theorem outputs_preserved {α : Type} (layers : List (Stage α)) (out : List Nat)
    (x y : Nat → α) (same : Agree (required layers out) x y) :
    Agree out (evaluate layers x) (evaluate layers y) := by
  induction layers generalizing x y with
  | nil => exact same
  | cons layer later ih =>
    exact ih (layer.eval x) (layer.eval y) (one_stage layer (required later out) x y same)

-- The caller may fill discarded positions arbitrarily after each block.
-- Only demanded output positions need to agree with that block's full evaluation.
inductive Sliced {α : Type} : List (Stage α) → List Nat → (Nat → α) → (Nat → α) → Prop where
  | nil {out x y} (kept : Agree out x y) : Sliced [] out x y
  | cons {layer later out x mid y}
      (kept : Agree (required later out) mid (layer.eval x))
      (tail : Sliced later out mid y) :
      Sliced (layer :: later) out x y

theorem sliced_preserved {α : Type} {layers : List (Stage α)} {out : List Nat}
    {x y : Nat → α} (proof : Sliced layers out x y) :
    Agree out y (evaluate layers x) := by
  induction proof with
  | nil kept =>
    intro p hp
    exact (kept p hp).symm
  | @cons layer later out x mid y kept tail ih =>
    have h := outputs_preserved later out mid (layer.eval x) kept
    intro p hp
    exact (ih p hp).trans (h p hp)

def Subset (left right : List Nat) : Prop := ∀ p ∈ left, p ∈ right

inductive Closed {α : Type} : List (Stage α) → List Nat → List Nat → Prop where
  | nil {input output} (contains : Subset output input) : Closed [] input output
  | cons {first later input mid output}
      (contains : Subset (mid.flatMap first.reads) input)
      (tail : Closed later mid output) : Closed (first :: later) input output

theorem needed_is_minimal {α : Type} {layers : List (Stage α)} {input output : List Nat}
    (closed : Closed layers input output) : Subset (required layers output) input := by
  induction closed with
  | nil h => exact h
  | @cons first later input mid output contains _ ih =>
    intro q hq
    obtain ⟨p, hp, hRead⟩ := List.mem_flatMap.mp hq
    exact contains q (List.mem_flatMap.mpr ⟨p, ih p hp, hRead⟩)

#print axioms outputs_preserved
#print axioms sliced_preserved
#print axioms needed_is_minimal

end SupervisedExecution
