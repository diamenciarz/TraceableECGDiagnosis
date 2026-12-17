type StarIconProps = {
  filled: boolean;
};

export function StarIcon({ filled }: StarIconProps) {
  return (
    <svg className="home-star-icon" viewBox="0 0 10 10" aria-hidden="true" focusable="false">
      <polygon
        points="5,0.6 6.3,3.5 9.5,3.7 7.1,5.8 7.9,9 5,7.4 2.1,9 2.9,5.8 0.5,3.7 3.7,3.5"
        fill={filled ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="0.85"
        strokeLinejoin="round"
      />
    </svg>
  );
}
