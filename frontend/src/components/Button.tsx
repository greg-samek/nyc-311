import type { ButtonHTMLAttributes } from "react";

type Variant = "solid" | "ghost" | "danger";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
}

const variantClass: Record<Variant, string> = {
  solid: "btn--solid",
  ghost: "btn--ghost",
  danger: "btn--danger",
};

export function Button({ variant = "solid", className, ...rest }: ButtonProps) {
  return <button className={`btn ${variantClass[variant]}${className ? " " + className : ""}`} {...rest} />;
}