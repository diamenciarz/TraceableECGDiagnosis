import {
  forwardRef,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type ReactNode,
} from "react";

import {
  useSearchCombobox,
  type SearchComboboxMode,
  type SearchComboboxResultsDisplay,
} from "../../hooks/useSearchCombobox";
import { Icon } from "./Icon";

export type SearchComboboxOption = {
  id: string;
  disabled?: boolean;
  separator?: boolean;
  content?: ReactNode;
  testId?: string;
  title?: string;
  ariaLabel?: string;
  className?: string;
  style?: CSSProperties;
  onActivate?: () => void;
  onDoubleClick?: () => void;
  onMiddleClick?: () => void;
};

export type SearchComboboxProps = {
  value: string;
  onChange: (value: string) => void;
  onClear?: () => void;
  placeholder?: string;
  inputLabel: string;
  inputTitle?: string;
  inputTestId?: string;
  inputId?: string;
  inputClassName?: string;
  status?: ReactNode;
  statusTestId?: string;
  mode: SearchComboboxMode;
  resultsDisplay?: SearchComboboxResultsDisplay;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  options: SearchComboboxOption[];
  emptyContent?: ReactNode;
  toolbar?: ReactNode;
  toolbarLabel?: string;
  listLabel: string;
  listTestId?: string;
  listClassName?: string;
  listId?: string;
  optionClassName?: string;
  className?: string;
  style?: CSSProperties;
  testId?: string;
  showClear?: boolean;
  extra?: ReactNode;
  children?: ReactNode;
  escapeEnabled?: boolean;
  onRequestContentFocus?: () => void;
  closeOnActivate?: boolean;
  autoOpenOnFocus?: boolean;
};

function SearchComboboxToolbar({
  children,
  label,
}: {
  children: ReactNode;
  label?: string;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [index, setIndex] = useState(0);

  const items = useCallback((): HTMLElement[] => {
    if (!ref.current) {
      return [];
    }
    return [...ref.current.querySelectorAll<HTMLElement>(
      "button:not([disabled]), [role='checkbox'], select",
    )];
  }, []);

  useEffect(() => {
    const nodes = items();
    if (index >= nodes.length && nodes.length > 0) {
      setIndex(0);
      return;
    }
    nodes.forEach((node, itemIndex) => {
      node.tabIndex = itemIndex === index ? 0 : -1;
    });
  });

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") {
      return;
    }
    const nodes = items();
    if (nodes.length === 0) {
      return;
    }
    event.preventDefault();
    const delta = event.key === "ArrowRight" ? 1 : -1;
    const next = (index + delta + nodes.length) % nodes.length;
    setIndex(next);
    nodes[next]?.focus();
  }

  return (
    <div
      ref={ref}
      role="toolbar"
      aria-label={label}
      className="search-combobox-toolbar"
      onKeyDown={onKeyDown}
    >
      {children}
    </div>
  );
}

export const SearchCombobox = forwardRef<HTMLInputElement, SearchComboboxProps>(
  function SearchCombobox(
    {
      value,
      onChange,
      onClear,
      placeholder,
      inputLabel,
      inputTitle,
      inputTestId,
      inputId,
      inputClassName,
      status,
      statusTestId,
      mode,
      resultsDisplay = "popup",
      open: openProp,
      defaultOpen = false,
      onOpenChange,
      options,
      emptyContent,
      toolbar,
      toolbarLabel,
      listLabel,
      listTestId,
      listClassName,
      listId,
      optionClassName,
      className = "",
      style,
      testId,
      showClear,
      extra,
      children,
      escapeEnabled = true,
      onRequestContentFocus,
      closeOnActivate,
      autoOpenOnFocus = true,
    },
    forwardedRef,
  ) {
    const containerRef = useRef<HTMLDivElement | null>(null);
    const innerInputRef = useRef<HTMLInputElement | null>(null);
    const [uncontrolledOpen, setUncontrolledOpen] = useState(defaultOpen);
    const [activeIndex, setActiveIndex] = useState<number | null>(null);
    const isOpenControlled = openProp !== undefined;
    const open = isOpenControlled ? openProp : uncontrolledOpen;
    const setOpen = useCallback((next: boolean) => {
      if (!isOpenControlled) {
        setUncontrolledOpen(next);
      }
      onOpenChange?.(next);
    }, [isOpenControlled, onOpenChange]);

    const setInputRef = useCallback((node: HTMLInputElement | null) => {
      innerInputRef.current = node;
      if (typeof forwardedRef === "function") {
        forwardedRef(node);
      } else if (forwardedRef) {
        forwardedRef.current = node;
      }
    }, [forwardedRef]);

    const shouldCloseOnActivate = closeOnActivate ?? mode === "jump";
    const selectableOptions = useMemo(
      () => options.filter((option) => !option.separator),
      [options],
    );

    const activateIndex = useCallback((index: number) => {
      const option = selectableOptions[index];
      if (!option || option.disabled) {
        return;
      }
      option.onActivate?.();
      if (shouldCloseOnActivate && resultsDisplay === "popup") {
        setOpen(false);
        setActiveIndex(null);
      }
    }, [resultsDisplay, selectableOptions, setOpen, shouldCloseOnActivate]);

    const combobox = useSearchCombobox({
      optionCount: selectableOptions.length,
      mode,
      resultsDisplay,
      open,
      onOpenChange: setOpen,
      activeIndex,
      onActiveIndexChange: setActiveIndex,
      onActivate: activateIndex,
      inputRef: innerInputRef,
      containerRef,
      escapeEnabled,
      onRequestContentFocus,
      listId,
    });

    const showList = resultsDisplay === "inline" || open;
    const showOptions = showList && (options.length > 0 || emptyContent != null);
    const clearVisible = showClear ?? value.trim().length > 0;

    const optionNodes = useMemo(() => {
      let selectableIndex = -1;
      return options.map((option) => {
        if (option.separator) {
          return (
            <div
              key={option.id}
              role="separator"
              data-testid={option.testId}
              className={option.className}
            />
          );
        }
        selectableIndex += 1;
        const index = selectableIndex;
        const selected = activeIndex === index;
        return (
          <div
            key={option.id}
            id={combobox.optionId(index)}
            role="option"
            tabIndex={-1}
            aria-selected={selected}
            aria-disabled={option.disabled || undefined}
            data-testid={option.testId}
            title={option.title}
            aria-label={option.ariaLabel}
            className={`search-combobox-option${selected ? " is-active" : ""}${option.disabled ? " is-disabled" : ""}${optionClassName ? ` ${optionClassName}` : ""}${option.className ? ` ${option.className}` : ""}`}
            style={option.style}
            onMouseEnter={() => {
              if (!option.disabled) {
                setActiveIndex(index);
              }
            }}
            onMouseDown={(event: ReactMouseEvent<HTMLDivElement>) => {
              if (event.button === 1) {
                event.preventDefault();
                option.onMiddleClick?.();
                return;
              }
              if (event.button === 0) {
                event.preventDefault();
              }
            }}
            onClick={(event) => {
              if (option.disabled) {
                return;
              }
              const target = event.target;
              const nested = target instanceof Element
                ? target.closest("button, a, input, select")
                : null;
              if (nested && nested !== event.currentTarget) {
                return;
              }
              activateIndex(index);
            }}
            onDoubleClick={() => {
              option.onDoubleClick?.();
            }}
          >
            {option.content}
          </div>
        );
      });
    }, [activateIndex, activeIndex, combobox, optionClassName, options]);

    return (
      <div
        ref={containerRef}
        className={`search-combobox${resultsDisplay === "popup" ? " is-popup" : ""}${className ? ` ${className}` : ""}`}
        style={style}
        data-testid={testId}
        onBlur={combobox.onContainerFocusOut}
        onPointerDown={combobox.onContainerPointerDown}
      >
        {toolbar ? (
          <SearchComboboxToolbar label={toolbarLabel}>
            {toolbar}
          </SearchComboboxToolbar>
        ) : null}
        <div className="search-combobox-input-row">
          <div className="search-input-wrap search-combobox-input-wrap">
            <input
              id={inputId}
              ref={setInputRef}
              className={inputClassName}
              value={value}
              placeholder={placeholder}
              aria-label={inputLabel}
              title={inputTitle}
              data-testid={inputTestId}
              role="combobox"
              aria-autocomplete="list"
              aria-expanded={showList}
              aria-controls={combobox.listId}
              aria-activedescendant={combobox.activeDescendantId}
              onChange={(event) => {
                onChange(event.target.value);
                if (!open) {
                  setOpen(true);
                }
              }}
              onFocus={() => {
                if (autoOpenOnFocus) {
                  setOpen(true);
                }
              }}
              onClick={() => {
                if (autoOpenOnFocus) {
                  setOpen(true);
                }
              }}
              onKeyDown={combobox.onInputKeyDown}
            />
            {status != null && status !== "" ? (
              <span
                className="search-combobox-status"
                data-testid={statusTestId}
                aria-live="polite"
              >
                {status}
              </span>
            ) : null}
            {clearVisible ? (
              <button
                className="search-clear-inline is-icon-only"
                onClick={() => {
                  onClear?.();
                  if (!onClear) {
                    onChange("");
                  }
                  innerInputRef.current?.focus();
                  setOpen(true);
                }}
                aria-label="Clear search"
                title="Clear search"
                type="button"
              >
                <Icon name="close" label="Clear search" showLabel={false} />
              </button>
            ) : null}
          </div>
        </div>
        {extra}
        {showOptions ? (
          <div
            id={combobox.listId}
            role="listbox"
            tabIndex={-1}
            aria-label={listLabel}
            data-testid={listTestId}
            className={`search-combobox-listbox${listClassName ? ` ${listClassName}` : ""}`}
          >
            {options.length > 0 ? optionNodes : emptyContent}
          </div>
        ) : null}
        {children}
      </div>
    );
  },
);
