import React from 'react';

const NAV_LINKS = [
  { href: '#demo', label: 'Demo' },
  { href: '#benchmarks', label: 'Benchmarks' },
  { href: '#architecture', label: 'Architecture' },
  { href: '#reproduce', label: 'Reproduce' },
];

export const Header: React.FC = () => {
  return (
    <header className="sticky top-0 z-30 border-b border-[#E2DDD2] bg-[#F7F5F0]/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <a
          href="#demo"
          className="inline-flex shrink-0 items-center gap-2.5 text-[#181A18] no-underline transition-opacity hover:opacity-80"
        >
          <svg
            width="20"
            height="20"
            viewBox="0 0 20 20"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
          >
            <rect x="1.5" y="7.5" width="2.2" height="5" rx="0.5" fill="#181A18" />
            <rect x="5.6" y="4.5" width="2.2" height="11" rx="0.5" fill="#181A18" />
            <rect x="9.7" y="2" width="2.2" height="16" rx="0.5" fill="#C84B28" />
            <rect x="13.8" y="6" width="2.2" height="8" rx="0.5" fill="#181A18" />
            <rect x="17.5" y="8.5" width="1.5" height="3" rx="0.5" fill="#52554F" />
          </svg>
          <span className="text-[15px] font-bold tracking-[-0.02em]">arbo-wake</span>
        </a>

        <nav aria-label="Primary navigation" className="hidden items-center gap-7 sm:flex">
          {NAV_LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              className="text-[13px] font-medium text-[#52554F] transition-colors hover:text-[#181A18]"
            >
              {link.label}
            </a>
          ))}
        </nav>

        <a
          href="https://github.com/arbo-team/arbo-wake"
          target="_blank"
          rel="noreferrer"
          className="inline-flex min-h-[36px] shrink-0 items-center gap-1.5 rounded-[4px] border border-[#CFC8B9] bg-[#FFFFFF] px-3 text-[12px] font-semibold text-[#181A18] transition-colors hover:border-[#181A18]"
        >
          <span>arbo-team repo</span>
          <svg
            width="12"
            height="12"
            viewBox="0 0 12 12"
            fill="none"
            aria-hidden="true"
            className="text-[#52554F]"
          >
            <path
              d="M3.5 8.5L8.5 3.5M8.5 3.5H4.5M8.5 3.5V7.5"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </a>
      </div>
    </header>
  );
};
