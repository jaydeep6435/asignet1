import { forwardRef, type ButtonHTMLAttributes, type ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { Link, type LinkProps } from "react-router-dom";

export type ButtonVariant =
  | "primary"
  | "secondary"
  | "subtle"
  | "ghost"
  | "danger"
  | "warning"
  | "success"
  | "link"
  | "icon";
export type ButtonSize = "sm" | "md" | "lg";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  loading?: boolean;
  leftIcon?: ReactNode;
  rightIcon?: ReactNode;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary: "rounded-[18px] aegis-btn-base aegis-btn-primary",
  secondary: "rounded-[18px] aegis-btn-base aegis-btn-pearl",
  subtle: "rounded-[18px] aegis-btn-base aegis-btn-subtle",
  ghost: "rounded-[18px] aegis-btn-base aegis-btn-ghost",
  danger: "rounded-[18px] aegis-btn-base aegis-btn-danger",
  warning: "rounded-[18px] aegis-btn-base aegis-btn-warning",
  success: "rounded-[18px] aegis-btn-base aegis-btn-success",
  link:
    "rounded-control bg-transparent border border-transparent text-[#263C33] hover:text-[#405B4C] hover:underline px-1",
  icon: "rounded-full aegis-btn-base aegis-btn-pearl text-[#4B5951] hover:text-[#263C33]",
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "h-8 px-3.5 text-xs font-medium gap-1.5",
  md: "h-9 px-4 text-xs font-semibold gap-2",
  lg: "h-10 px-5 text-sm font-semibold gap-2",
};

const ICON_SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "h-8 w-8 p-0",
  md: "h-9 w-9 p-0",
  lg: "h-10 w-10 p-0",
};

function getButtonClasses(
  variant: ButtonVariant,
  size: ButtonSize,
  className: string
): string {
  const sizeClass =
    variant === "icon"
      ? ICON_SIZE_CLASSES[size]
      : variant === "link"
        ? size === "lg"
          ? "h-auto py-1 text-sm gap-1.5"
          : "h-auto py-0.5 text-xs gap-1"
        : SIZE_CLASSES[size];

  return `inline-flex items-center justify-center whitespace-nowrap ${VARIANT_CLASSES[variant]} ${sizeClass} ${className}`;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      variant = "primary",
      size = "md",
      loading = false,
      disabled,
      leftIcon,
      rightIcon,
      children,
      className = "",
      type = "button",
      ...rest
    },
    ref
  ) => {
    const isDisabled = Boolean(disabled || loading);

    return (
      <button
        ref={ref}
        type={type}
        disabled={isDisabled}
        className={getButtonClasses(variant, size, className)}
        {...rest}
      >
        {loading ? (
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
        ) : (
          leftIcon && <span className="shrink-0">{leftIcon}</span>
        )}
        {children}
        {!loading && rightIcon && <span className="shrink-0">{rightIcon}</span>}
      </button>
    );
  }
);

Button.displayName = "Button";

export interface IconButtonProps
  extends Omit<ButtonProps, "variant" | "leftIcon" | "rightIcon"> {
  "aria-label": string;
}

export const IconButton = forwardRef<HTMLButtonElement, IconButtonProps>(
  ({ size = "sm", ...rest }, ref) => {
    return <Button ref={ref} variant="icon" size={size} {...rest} />;
  }
);

IconButton.displayName = "IconButton";

export interface ButtonLinkProps extends LinkProps {
  variant?: Exclude<ButtonVariant, "icon">;
  size?: ButtonSize;
  leftIcon?: ReactNode;
  rightIcon?: ReactNode;
  className?: string;
}

export const ButtonLink = forwardRef<HTMLAnchorElement, ButtonLinkProps>(
  (
    {
      variant = "secondary",
      size = "sm",
      leftIcon,
      rightIcon,
      children,
      className = "",
      ...rest
    },
    ref
  ) => {
    return (
      <Link
        ref={ref}
        className={getButtonClasses(variant, size, className)}
        {...rest}
      >
        {leftIcon && <span className="shrink-0">{leftIcon}</span>}
        {children}
        {rightIcon && <span className="shrink-0">{rightIcon}</span>}
      </Link>
    );
  }
);

ButtonLink.displayName = "ButtonLink";
