import type { SVGProps } from 'react'

type P = SVGProps<SVGSVGElement>

const base = (props: P) => ({
  width: 20,
  height: 20,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.7,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
  ...props,
})

export const BowlIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M3.5 11h17a8.5 8.5 0 0 1-8.5 8.5A8.5 8.5 0 0 1 3.5 11Z" />
    <path d="M8.5 11c0-1.9-.9-2.6-.9-4.2 0-1.2.8-2 1.7-2" />
    <path d="M13 11c0-1.6.8-2.3.8-3.8 0-1.1-.7-1.9-1.5-1.9" />
  </svg>
)

export const SendIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M4 12 20 4l-6.5 16-2.6-6.4L4 12Z" />
  </svg>
)

export const StopIcon = (props: P) => (
  <svg {...base(props)}>
    <rect x="6.5" y="6.5" width="11" height="11" rx="2" />
  </svg>
)

export const SearchIcon = (props: P) => (
  <svg {...base(props)}>
    <circle cx="10.5" cy="10.5" r="6.5" />
    <path d="m15.5 15.5 4.5 4.5" />
  </svg>
)

export const CloseIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M6 6l12 12M18 6 6 18" />
  </svg>
)

export const MenuIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M4 7h16M4 12h16M4 17h16" />
  </svg>
)

export const WarningIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M12 4.5 21 19H3l9-14.5Z" />
    <path d="M12 10v4M12 16.6v.4" />
  </svg>
)

export const BookIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M4.5 5.5A2.5 2.5 0 0 1 7 3h12v15H7a2.5 2.5 0 0 0-2.5 2.5V5.5Z" />
    <path d="M4.5 20.5A2.5 2.5 0 0 1 7 18h12v3H7a2.5 2.5 0 0 1-2.5-2.5Z" />
  </svg>
)

export const ChevronIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="m9 6 6 6-6 6" />
  </svg>
)

export const SparkIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M12 3.5 13.7 9l5.4 1.7-5.4 1.7L12 17.9l-1.7-5.5L4.9 10.7 10.3 9 12 3.5Z" />
  </svg>
)

export const ActivityIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M3 12h4l2.2-6 4 12 2.3-6H21" />
  </svg>
)

export const CodeIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="m8.5 8-4 4 4 4M15.5 8l4 4-4 4" />
  </svg>
)

export const EyeIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z" />
    <circle cx="12" cy="12" r="2.6" />
  </svg>
)

export const DownloadIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M12 4v11M7.5 11.5 12 16l4.5-4.5M4.5 19.5h15" />
  </svg>
)

export const TrashIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M4.5 6.5h15M9.5 6V4.5h5V6M6.5 6.5l1 13h9l1-13M10 10.5v5M14 10.5v5" />
  </svg>
)

export const CopyIcon = (props: P) => (
  <svg {...base(props)}>
    <rect x="8.5" y="8.5" width="11" height="11" rx="2" />
    <path d="M5.5 15.5h-1a2 2 0 0 1-2-2v-9a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
  </svg>
)

export const ArrowLeftIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M19 12H5M11 6l-6 6 6 6" />
  </svg>
)

export const ListIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M4 6.5h16M4 12h16M4 17.5h10" />
  </svg>
)

export const PlusIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M12 5v14M5 12h14" />
  </svg>
)

export const ChatIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M4 6.5A2.5 2.5 0 0 1 6.5 4h11A2.5 2.5 0 0 1 20 6.5v7a2.5 2.5 0 0 1-2.5 2.5H9l-4.2 3.2c-.8.6-1.8 0-1.8-.9V6.5Z" />
  </svg>
)

export const ChevronDownIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="m6 9 6 6 6-6" />
  </svg>
)

export const HeartIcon = (props: P) => (
  <svg {...base(props)}>
    <path d="M12 20s-7.5-4.3-7.5-9.4A4.1 4.1 0 0 1 12 7.6a4.1 4.1 0 0 1 7.5 3c0 5.1-7.5 9.4-7.5 9.4Z" />
  </svg>
)

export const DiceIcon = (props: P) => (
  <svg {...base(props)}>
    <rect x="4" y="4" width="16" height="16" rx="4" />
    <circle cx="9" cy="9" r="1.15" fill="currentColor" stroke="none" />
    <circle cx="15" cy="15" r="1.15" fill="currentColor" stroke="none" />
    <circle cx="12" cy="12" r="1.15" fill="currentColor" stroke="none" />
  </svg>
)
